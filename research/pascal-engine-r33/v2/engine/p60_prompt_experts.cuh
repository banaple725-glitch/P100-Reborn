#pragma once
#include "p60_runtime.cuh"
#include "p60_feed.hpp"
#include "p60_grouped_view.hpp"
#include <numeric>
namespace p60 {namespace moe {
// A bank returns separate rows when the final merge must follow global
// rank order. A channel or expert partition can instead return the ordered
// weighted sum of its local rows. Never interchange those two reductions.
enum class Result { RankRows, ExpertSum, ChannelSum };
static __global__ void index_ranks(const Rank *routes,int *lists,int pos,int k,int first,int experts){
    // Stable expert-local row indices are useful for predictable tail blocks.
    // Unique rank IDs per position make a count+1 page sufficient per expert.
    int e=blockIdx.x,t=threadIdx.x;
    if(e>=experts)return;
    int *out=lists+e*(pos+1);
    __shared__ int prefix[8],offset;
    if(!t)offset=0;
    __syncthreads();
    for(int base=0;base<pos*k;base+=256){
        int j=base+t,warp=t>>5,l=t&31;
        bool match=j<pos*k && routes[j].id==first+e;
        unsigned mask=__ballot_sync(0xffffffffu,match);
        if(!l)prefix[warp]=__popc(mask);
        __syncthreads();
        int index=offset;
        for(int w=0;w<warp;++w)index+=prefix[w];
        if(match)out[1+index+__popc(mask&((1u<<l)-1u))]=j;
        __syncthreads();
        if(t==255)offset=index+prefix[7];
        __syncthreads();
    }
    if(!t)out[0]=offset;
}

// Global rank order, or a partial sum belonging to one physical bank.
// Keep the first multiplication distinct for the original rank-row ABI.
template<bool Ordered>
static __global__ void collect_ranks(const Rank *selection,const float *rows,const int *inverse,
        int h,int k,int n,int first,int banks,float *routed,const float *shared,const float *mod,float *result){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=h*n)return;
    float sum=0.f;
    int t=i/h;
    for(int j=0;j<k;++j){
        int a=t*k+j;
        if(!Ordered && unsigned(selection[a].id-first)>=unsigned(banks))continue;
        const float v=rows[(Ordered?inverse[a]:a)*h+i%h];
        sum=Ordered && !j?__fmul_rn(v,selection[a].weight):__fmaf_rn(v,selection[a].weight,sum);
    }
    if constexpr(Ordered){
        if(routed)routed[i]=sum;
        if(shared){
            float weight=mod?1.f/(1.f+expf(-mod[t])):1.f;
            sum=__fadd_rn(sum,__fmul_rn(shared[i],weight));
        }
    }
    result[i]=sum;
}
// Device-side counterpart of the grouped row schedule. One warp
// counts the complete *and* partially occupied tiles in bank order.
// The products only read this list. Their source index and scatter
// ordinal remain the rank of the original position.
static __global__ void tile_directory(const int *lists,int pitch,int experts,int *work){
    const int t=threadIdx.x;
    int base=0;
    for(int b=0;b<experts;b+=32){
        const int e=b+t;
        const int tiles=e<experts?(lists[e*pitch]+31)/32:0;
        int end=tiles;
        #pragma unroll
        for(int delta=1;delta<32;delta*=2){
            int other=__shfl_up_sync(0xffffffffu,end,delta);
            if(t>=delta)end+=other;
        }
        for(int j=0;j<tiles;++j){
            const int offset=1+2*(base+end-tiles+j);
            work[offset]=e;
            work[offset+1]=j*32;
        }
        base+=__shfl_sync(0xffffffffu,end,31);
    }
    if(!t)work[0]=base;
}
struct PromptExperts {
    int h,k,experts,positions;
    Result form;
    int ranks()const{return positions*k;}
    static PromptExperts lower(int hidden,const RouteSpec &rule,int n,Result mode){
        require(n>0 && hidden>0 && rule.valid() && n<=INT_MAX/rule.k &&
                n*rule.k<=INT_MAX/hidden,"prompt rank extent");
        return {hidden,rule.k,rule.experts,n,mode};
    }
    static size_t list_bytes(size_t positions,size_t local){
        return sizeof(int)*(positions+1)*local;
    }
    // Sum ceil(n_e/32) <= floor((total ranks+31*banks)/32).
    // No assumption about balance or the number of empty experts.
    static size_t tile_limit(size_t positions,int k,size_t banks){
        return std::min((positions*k+31*banks)/32,((positions+31)/32)*banks);
    }
    static size_t order_bytes(size_t positions,int k,int banks){
        const char *v=std::getenv("P60_TENSOR_TILE_DIRECTORY");
        const bool compact=v && std::atoi(v);
        return list_bytes(positions,banks)+(compact?sizeof(int)*(1+2*tile_limit(positions,k,banks)):0);
    }
    int *directory(int *order,size_t available,int banks,cudaStream_t st)const{
        const size_t offset=list_bytes(positions,banks);
        const size_t bytes=sizeof(int)*(1+2*tile_limit(positions,k,banks));
        require(offset<=available && bytes<=available-offset,"expert tile directory");
        int *work=order+offset/sizeof(int);
        tile_directory<<<1,32,0,st>>>(order,positions+1,banks,work);
        return work;
    }
    void index(const Rank *chosen,int *order,size_t available,int first,int banks,cudaStream_t s)const{
        require(form!=Result::RankRows && first>=0 && banks>0 && first<=experts-banks &&
                list_bytes(positions,banks)<=available,"prompt rank list");
        index_ranks<<<banks,256,0,s>>>(chosen,order,positions,k,first,banks);
    }
    struct Slice {int id,offset,rows;};
    struct Job {
        const GroupedView *view;
        int start,count,tiles;
        std::vector<Slice> batches;
    };
    // Counting sort whatever physical layout the bank advertises.
    // Retain the original position/rank ordinal within each expert. Estimate
    // matrix jobs by occupied 32-row tiles before scheduling heavy banks.
    std::vector<Job> group(const std::vector<GroupedView> &banks,const Rank *selected,
            int *token,int *inverse)const{
        require(form==Result::RankRows,"expert row exchange");
        std::vector<int> counts(experts,0),cursor(experts,-1);
        for(int i=0;i<ranks();++i)++counts.at(selected[i].id);
        std::vector<Job> jobs;
        int end=0;
        for(const auto &v:banks){
            Job job{&v,end,0,0,{}};
            for(int j=0;j<v.count;++j){
                int logical=v.expert_at(j),rows=counts.at(logical);
                if(!rows)continue;
                require(cursor[logical]<0 && rows<=positions && end<=ranks()-rows,"invalid route multiplicity");
                cursor[logical]=end;end+=rows;
                job.batches.push_back({logical,job.count,rows});job.count+=rows;
                job.tiles+=(rows+31)/32;
            }
            if(job.count)jobs.push_back(std::move(job));
        }
        require(end==ranks(),"expert not resident");
        for(int i=0;i<end;++i){
            int off=cursor[selected[i].id]++;
            token[off]=i/k;inverse[i]=off;
        }
        std::stable_sort(jobs.begin(),jobs.end(),[](const Job &a,const Job &b){
            return a.tiles!=b.tiles?a.tiles>b.tiles:a.count>b.count;
        });
        return jobs;
    }
    void collect(cudaStream_t s,const Rank *selected,const float *rows,float *out,
           int first,int banks,const int *inverse=nullptr,float *routed=nullptr,
           const float *shared=nullptr,const float *mod=nullptr)const{
        dim3 grid((h*positions+255)/256);
        if(form==Result::RankRows){
            require(inverse && first==0 && banks==experts && (!mod || shared),"ordered expert gather");
            collect_ranks<true><<<grid,256,0,s>>>(selected,rows,inverse,h,k,positions,0,banks,routed,shared,mod,out);
        }else{
            require(!inverse && !routed && !shared && !mod && first>=0 && banks>0 && first<=experts-banks,
                    "local expert gather");
            collect_ranks<false><<<grid,256,0,s>>>(selected,rows,nullptr,h,k,positions,first,banks,nullptr,nullptr,nullptr,out);
        }
    }
};
}} // namespace p60::moe
