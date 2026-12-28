#pragma once
#include "p60_runtime.cuh"
#include "p60_thread_memory.hpp"
#include "p60_input_plan.hpp"
#include <chrono>
#include <cfloat>
#include <iomanip>

// Plain greedy decoding, one request. No embedding or head parameter is
// derived from calibration data. The codec handles text only.
namespace p60 { namespace language {
// The host may refill a pinned token or a side-input row as soon as
// the last DMA using that slot has finished. The next decoder iteration
// remains ordered on the owner lane, including all remote page users.
// There is no lookahead beyond known input IDs and no event on decode.
class HostInput {
    cudaEvent_t consumed=nullptr;
    const Lane &owner;
    bool pending=false;
    int uses=0;
public:
    HostInput(const Lane &lane,bool local):owner(lane){
        if(local && std::getenv("P60_QUEUE_INPUT")){
            owner.select();
            check(cudaEventCreateWithFlags(&consumed,cudaEventDisableTiming));
        }
    }
    HostInput(const HostInput&)=delete;
    ~HostInput(){if(consumed){cudaSetDevice(owner.device);cudaEventDestroy(consumed);}}
    void acquire(){
        if(!pending)return;
        owner.select();check(cudaEventSynchronize(consumed));
        pending=false;
    }
    void uploaded(bool queue){
        if(!consumed || !queue)return;
        check(cudaEventRecord(consumed,owner.stream));
        pending=true;++uses;
    }
    bool queued()const{return pending;}
    void dump(std::ostream &out)const{
        if(consumed)out<<"input_release queued="<<uses<<" stage=upload\n";
    }
};
struct Request {
    int vocab=0,limit=0;
    float epsilon=0;
    std::vector<int> stop,prompt;
    void read(const char *path){
        std::ifstream stream(path);
        size_t ns=0,np=0;
        require(bool(stream>>vocab>>epsilon>>limit>>ns>>np) && vocab>0 && vocab<=INT_MAX/2 &&
                epsilon>0 && std::isfinite(epsilon) && limit>0 && ns>0 && ns<=size_t(vocab) &&
                np>0 && np<=size_t(INT_MAX-limit),"text request header");
        stop.resize(ns);prompt.resize(np);
        for(auto *list:{&stop,&prompt}){
            for(int &id:*list)require(bool(stream>>id) && id>=0 && id<vocab,"invalid input or end token");
        }
    }
    size_t positions()const{return prompt.size()+limit-1;}
    bool ended(int id)const{return std::find(stop.begin(),stop.end(),id)!=stop.end();}
    uint64_t primary_bytes(int hidden)const{
        return (2ull*vocab+8ull)*hidden+sizeof(int)*((std::getenv("P60_DEVICE_INPUT")?prompt.size():1)+int(std::getenv("P60_DEVICE_VOTE")!=nullptr)); // embeddings, gamma, normalized output
    }
    uint64_t shard_bytes(int hidden,int parts)const{
        return rows_bytes(hidden,(uint64_t(vocab)+parts-1)/parts);
    }
    uint64_t rows_bytes(int hidden,uint64_t rows)const{
        const uint64_t tiles=std::getenv("P60_DEVICE_VOTE")?((rows+1023)/1024):0;
        return (2ull*hidden+4)*rows+4ull*hidden+(1+tiles)*(sizeof(float)+sizeof(int));
    }
};

// The native single-sequence runtime. A tiled prefill may consume
// [0,begin) in advance. The final known position supplies the first
// vote. Further steps consume only the preceding, committed token.
// The backend binds its model once and supplies a concrete inline
// callable. No virtual calls, parsing, or selection in the steady loop.
struct Generation {
    using Clock=std::chrono::steady_clock;
    Clock::time_point first{};
    int last=-1,count=0;
    int original=-1,policy_error=0;
    unsigned node=0;
    bool preferred=false,requested=false;
    void dump_thread(std::ostream &out)const{
        if(requested)out<<"thread_memory preferred="<<preferred<<" original="<<original
                        <<" node="<<node<<" error="<<policy_error<<"\n";
    }
    // Relative host arrival after the readout has returned. Keep the
    // original end-to-end elapsed wall clock, including the token sink.
    std::vector<double> arrivals;
    void write_times(const std::string &output)const{
        const auto slash=output.find_last_of("/\\");
        const auto root=slash==std::string::npos?std::string():output.substr(0,slash+1);
        std::ofstream times(root+"arrivals-ms.txt");
        times<<std::setprecision(12);
        for(double t:arrivals)times<<t<<'\n';
        times.close();require(bool(times),"native arrival stream");
    }
    double elapsed=0;
    int intervals()const{return count-1;}
    double rate()const{return elapsed>0?1000.*intervals()/elapsed:0.;}
    double first_ms(Clock::time_point start)const{
        return std::chrono::duration<double,std::milli>(first-start).count();
    }
};
template<class Step,class Emit>
inline Generation generate(const Request &req,size_t begin,Step step,Emit emit){
    using Clock=Generation::Clock;
    Generation measured;
    measured.requested=std::getenv("P60_THREADS_LOCAL")!=nullptr;
    backend::ThreadMemory policy(measured.requested);
    measured.preferred=policy.active();measured.node=policy.node;
    measured.original=policy.before;measured.policy_error=policy.error;
    const size_t last_prompt=req.prompt.size()-1;
    require(begin<=last_prompt && req.limit>0,"native generation prefix");
    for(size_t t=begin;t<last_prompt;++t)
        step(t,req.prompt[t],false,0);
    measured.arrivals.reserve(req.limit);
    int input=req.prompt.back();
    for(int i=0;i<req.limit;++i){
        int next=step(last_prompt+size_t(i),input,true,i);
        const auto delivered=Clock::now();
        if(!i)measured.first=delivered;
        measured.arrivals.push_back(std::chrono::duration<double,std::milli>(delivered-measured.first).count());
        require(next>=0 && next<req.vocab,"native generation token outside vocabulary");
        emit(next,measured.first,i);
        measured.last=next;measured.count=i+1;
        if(req.ended(next))break;
        input=next;
    }
    measured.elapsed=std::chrono::duration<double,std::milli>(Clock::now()-measured.first).count();
    return measured;
}
struct Best {float value;int index;};
__host__ __device__ inline Best better(Best a,Best b){
    return b.value>a.value || (b.value==a.value && b.index<a.index)?b:a;
}
// The first layer advances its position once at the end of every
// consumed input. Only after the complete prompt does the next lookup
// read the decision for the immediately preceding output.
static __global__ void cursor_lookup(const half *table,const int *input,int count,const int *cursor,
                                    const int *winner,float *out,int hidden){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const int pos=*cursor;
    const int id=pos<count?input[pos]:*winner;
    if(i<hidden)out[i]=__half2float(table[size_t(id)*hidden+i]);
}
static __global__ void indirect(const half *table,const int *token,float *out,int hidden){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<hidden)out[i]=__half2float(table[size_t(*token)*hidden+i]);
}
static __global__ void choose(const float *in,int count,int first,Best *best){
    __shared__ Best values[256];
    const int t=threadIdx.x;
    Best x{-FLT_MAX,INT_MAX};
    for(int i=t;i<count;i+=256)x=better(x,Best{in[i],first+i});
    values[t]=x;
    __syncthreads();
    for(int delta=128;delta;delta>>=1){
        if(t<delta)values[t]=better(values[t],values[t+delta]);
        __syncthreads();
    }
    if(!t)*best=values[0];
}

}} // p60::language
