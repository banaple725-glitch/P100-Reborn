#pragma once
#include "p60_plan_replay.cuh"
#include <cuda_fp16.h>
namespace p60 { namespace v2 {
// Static, same-device compression + consumer. The caller keeps the stream
// and pool lease until both operations have been enqueued. No host transfer
// or peer-device wait is captured. All inputs are still read at launch.
struct HcProducer {
    const uint4 *weights=nullptr;
    const float2 *x=nullptr;
    float *scaled=nullptr,*silu=nullptr;
    half *packed=nullptr;
};
void issue_hc_rows(cudaStream_t stream,HcProducer p);
struct HcWiring {
    HcProducer source;
    std::array<const void*,6> target;
    unsigned mode;
    bool operator==(const HcWiring &b)const{
        return mode==b.mode && target==b.target &&
            source.weights==b.source.weights && source.x==b.source.x &&
            source.scaled==b.source.scaled && source.silu==b.source.silu &&
            source.packed==b.source.packed;
    }
};
struct HcTicket {
    HcProducer data{};
    bool outstanding=false;
    void emit(cudaStream_t lane){
        if(outstanding)issue_hc_rows(lane,data);
        outstanding=false;
    }
    // Each active HC weight pointer has at most one graph in the current
    // shape. Temporary tensor changes always take the eager emission path.
    template<class Body>
    bool attach(int d,cudaStream_t stream,unsigned mode,std::array<const void*,6> args,Body body){
        if(!data.weights || !data.packed){
            emit(stream);body(stream);return false;
        }
        struct Entry {
            const uint4 *matrix=nullptr;
            Replay<HcWiring> run;
        };
        // At most 5 transformer blocks on an owner, two HC inputs per block.
        // A different adapter and shape can use the original primitive.
        static thread_local Entry plans[10][10];
        if(d<0 || d>=10){emit(stream);body(stream);return false;}
        HcWiring key{data,args,mode};
        for(auto &it:plans[d]){
            if(!it.matrix){
                cudaStreamCaptureStatus status;
                CUDA_CHECK(cudaStreamIsCapturing(stream,&status));
                if(status!=cudaStreamCaptureStatusNone)break;
                CUDA_CHECK(it.run.bind(d,stream,key,[&](cudaStream_t lane){
                    issue_hc_rows(lane,data);
                    body(lane);
                }));
                it.matrix=data.weights;
            }
            if(it.matrix!=data.weights)continue;
            if(it.run.matches(d,stream,key)){
                CUDA_CHECK(it.run.submit());
                outstanding=false;
                return true;
            }
            break;
        }
        emit(stream);body(stream);return false;
    }
};
}} // namespace p60::v2
