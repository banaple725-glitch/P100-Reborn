#pragma once
#include "p60_prompt_experts.cuh"
#include "p60_panel_math.cuh"
#include "p60_routed.cuh"
#include <numeric>

namespace p60 {namespace panel {
static __global__ void take_rows(const half *input,const int *source,half *grouped,int h,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n*h)grouped[i]=input[source[i/h]*h+i%h];
}
static __global__ void swiglu(const float *gate,const float *up,float *out,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)out[i]=fast::scalar_silu(gate[i])*up[i];
}
// Shared experts with a single scalar gate use a transposed, dense F32
// projection. Sum row pairs first, then the eight warp totals.
static __global__ void dot_gate(const float2 *x,const float2 *w,float *out,int pairs){
    __shared__ float totals[8];
    int t=threadIdx.x;
    float sum=0.f;
    for(int j=t;j<pairs;j+=256){
        const float2 v=x[blockIdx.x*pairs+j],a=w[j];
        sum+=v.x*a.x;sum+=v.y*a.y;
    }
    sum=fast::sum_xor<32>(sum);
    if(!(t&31))totals[t/32]=sum;
    __syncthreads();
    if(t<32){
        sum=fast::sum_xor<32>(t<8?totals[t]:0.f);
        if(!t)out[blockIdx.x]=sum;
    }
}
struct GroupedWorker {
    const int h,width;
    Lane lane;
    Product product;
    Storage input,src,sorted,gate,up,hidden,output;
    GroupedWorker(int d,int n,int hidden_size,int intermediate,int k):
         h(hidden_size),width(intermediate),lane(d),product(lane,n,std::max(h,width),std::max(h,width)){
        input.reserve(d,2ull*h*n);
        src.reserve(d,4ull*n*k);
        sorted.reserve(d,2ull*h*n*k);
        output.reserve(d,4ull*h*n*k);
        gate.reserve(d,4ull*width*n*k);up.reserve(d,gate.bytes);hidden.reserve(d,gate.bytes);
    }
    using Slice=moe::PromptExperts::Slice;
    void launch(const GroupedView &v,const std::vector<Slice> &batches,const int *tokens,
                int count,int n,const half *page,float *back,const Lane &origin){
        if(count==0)return;
        require(lane.device==v.device && h==v.hidden && width==v.width,"incompatible expert slice");
        lane.select();
        auto s=lane.stream;
        const bool local=lane.device==origin.device;
        lane.wait(origin);
        if(!local)check(cudaMemcpyAsync(input.p,page,2ull*h*n,cudaMemcpyHostToDevice,s));
        check(cudaMemcpyAsync(src.p,tokens,4ull*count,cudaMemcpyHostToDevice,s));
        take_rows<<<(count*h+255)/256,256,0,s>>>(input.get<half>(),src.get<int>(),sorted.get<half>(),h,count);
        for(const auto &b:batches){
            const auto w=v.at(b.id);
            const half *x=sorted.get<half>()+b.offset*h;
            float *a=gate.get<float>()+b.offset*width,*u=up.get<float>()+b.offset*width;
            float *z=hidden.get<float>()+b.offset*width;
            product.project(w.gate.tensor,x,a,width,b.rows,h);
            product.project(w.up.tensor,x,u,width,b.rows,h);
            swiglu<<<(width*b.rows+255)/256,256,0,s>>>(a,u,z,width*b.rows);
            product.project(w.down.tensor,z,output.get<float>()+b.offset*h,h,b.rows,width);
        }
        check(cudaMemcpyAsync(back,output.p,4ull*h*count,
                              local?cudaMemcpyDeviceToDevice:cudaMemcpyDeviceToHost,s));
        lane.publish();
    }
};
// Expert grouping uses a transient token permutation. The resident decode
// banks remain in place. A single CPU page holds disjoint reply spans in
// bank order; inverse[] restores global rank order before accumulation.
class GroupedPrompt {
    const int capacity,h,width,picks,experts;
    Storage cpu_rows,cpu_inputs,cpu_indices,cpu_ranks,rows;
    Storage locations;
    cudaEvent_t selection_ready=nullptr;
public:
    Product &product;
    std::map<int,std::unique_ptr<GroupedWorker>> devices;
    Storage logits,ranks,inverse,routed,shared,modulator,gate,up,hidden;
    GroupedPrompt(Product &prod,int n,int hidden_size,int intermediate,int shared_size,
                  const RouteSpec &rule,const std::vector<GroupedView> &banks)
              :capacity(n),h(hidden_size),width(intermediate),picks(rule.k),experts(rule.experts),product(prod){
        require(n>0 && h>0 && !(h%2) && width>0 && rule.valid() && !rule.selection_bias,"grouped SwiGLU plan");
        int d=prod.lane.device;
        for(const auto &v:banks)devices[v.device]=std::make_unique<GroupedWorker>(v.device,n,h,width,picks);
        prod.lane.select();
        logits.reserve(d,4ull*n*experts);
        cpu_ranks.reserve(-1,sizeof(Rank)*n*picks);
        ranks.reserve(d,cpu_ranks.bytes);
        locations.reserve(d,experts*sizeof(Slot));
        check(cudaMemsetAsync(locations.p,0,locations.bytes,prod.lane.stream));
        cpu_rows.reserve(-1,4ull*n*picks*h);
        cpu_inputs.reserve(-1,2ull*n*h);
        cpu_indices.reserve(-1,8ull*n*picks);
        rows.reserve(d,cpu_rows.bytes);
        inverse.reserve(d,4ull*n*picks);
        routed.reserve(d,4ull*n*h);
        if(shared_size){
            shared.reserve(d,4ull*n*h);
            modulator.reserve(d,4ull*n);
            gate.reserve(d,4ull*n*shared_size);up.reserve(d,gate.bytes);hidden.reserve(d,gate.bytes);
        }
    }
    ~GroupedPrompt(){
        if(selection_ready){cudaSetDevice(product.lane.device);cudaEventDestroy(selection_ready);}
    }
    void forward(const std::vector<GroupedView> &banks,const RouteSpec &rule,const float *router,
                 const float *x,float *y,int n,int sw,const half *common=nullptr,const float *ctrl=nullptr){
        require(n>0 && n<=capacity && rule.experts==experts && rule.k==picks && rule.valid() &&
                !rule.selection_bias && router && x && y && ((common && sw>0 && gate.bytes>=4ull*sw*n) ||
                (!sw && !common && !ctrl)),"invalid grouped expert inputs");
        const Lane &lane=product.lane;
        lane.select();
        auto stream=lane.stream;
        const auto plan=moe::PromptExperts::lower(h,rule,n,moe::Result::RankRows);
        const int total=plan.ranks();
        product.project(router,x,logits.get<float>(),experts,n,h);
        if(rule.native()){
            bank::ordered_routes<<<n,32,0,stream>>>(logits.get<float>(),ranks.get<Rank>(),locations.get<Slot>(),
                    rule.clamp,rule.scale,rule.denominator_bias);
        }else{
            kernels::route_many<<<n,256,0,stream>>>(logits.get<float>(),nullptr,rule,locations.get<Slot>(),ranks.get<Rank>());
        }
        check(cudaMemcpyAsync(cpu_ranks.p,ranks.p,total*sizeof(Rank),cudaMemcpyDeviceToHost,stream));
        if(!selection_ready)check(cudaEventCreateWithFlags(&selection_ready,cudaEventDisableTiming));
        check(cudaEventRecord(selection_ready,stream));
        const half *packet=product.pack(x,h*n);
        auto local=devices.find(lane.device);
        if(local!=devices.end())check(cudaMemcpyAsync(local->second->input.p,packet,2ull*h*n,cudaMemcpyDeviceToDevice,stream));
        check(cudaMemcpyAsync(cpu_inputs.p,packet,2ull*h*n,cudaMemcpyDeviceToHost,stream));
        lane.publish();
        if(common){
            product.project(common,packet,gate.get<float>(),sw,n,h);
            product.project(common+sw*h,packet,up.get<float>(),sw,n,h);
            swiglu<<<(sw*n+255)/256,256,0,stream>>>(gate.get<float>(),up.get<float>(),hidden.get<float>(),sw*n);
            product.project(common+2*sw*h,hidden.get<float>(),shared.get<float>(),h,n,sw);
            if(ctrl)dot_gate<<<n,256,0,stream>>>(reinterpret_cast<const float2*>(x),reinterpret_cast<const float2*>(ctrl),
                                                modulator.get<float>(),h/2);
        }
        // Only the rank list is inspected on the host. Copies and the
        // shared branch execute while the CPU computes the permutation.
        check(cudaEventSynchronize(selection_ready));
        int *token=cpu_indices.get<int>(),*undo=token+total;
        const auto jobs=plan.group(banks,cpu_ranks.get<Rank>(),token,undo);
        for(auto &job:jobs){
            const auto &v=*job.view;
            auto &bank=*devices.at(v.device);
            auto &dest=v.device==lane.device?rows:cpu_rows;
            bank.launch(v,job.batches,token+job.start,job.count,n,cpu_inputs.get<half>(),
                        dest.get<float>()+h*job.start,lane);
        }
        lane.select();
        check(cudaMemcpyAsync(inverse.p,undo,4ull*total,cudaMemcpyHostToDevice,stream));
        // Each range is disjoint. Stream events keep both CPU pages alive
        // through the consumer's DMA, including on a device with no work.
        for(auto it=jobs.rbegin();it!=jobs.rend();++it){
            int id=it->view->device;
            lane.wait(devices.at(id)->lane);
            if(id!=lane.device){
                size_t off=size_t(h)*it->start;
                check(cudaMemcpyAsync(rows.get<float>()+off,cpu_rows.get<float>()+off,
                            4ull*h*it->count,cudaMemcpyHostToDevice,stream));
            }
        }
        plan.collect(stream,ranks.get<Rank>(),rows.get<float>(),y,0,experts,inverse.get<int>(),
                     routed.get<float>(),common?shared.get<float>():nullptr,ctrl?modulator.get<float>():nullptr);
        check(cudaGetLastError());
    }
};
}} // namespace p60::panel
