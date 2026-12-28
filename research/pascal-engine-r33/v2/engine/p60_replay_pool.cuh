#pragma once
#include "p60_plan_replay.cuh"
namespace p60 { namespace v2 {
// More than one static binding may be used by the same graph emitter, e.g.
// a prompt boundary followed by a decode arena. A live binding is never
// edited. The exact source pointers still guard every launch.
template<class Binding,int Capacity>struct ReplayPool {
    Replay<Binding> slots[Capacity];
    unsigned bound=0;
    unsigned hits=0,misses=0,captures=0;
    template<class Emit>cudaError_t issue(int d,cudaStream_t s,const Binding &key,Emit emit,bool &ran){
        ran=false;
        for(unsigned i=0;i<bound;i++){
            if(!slots[i].matches(d,s,key))continue;
            ++hits;ran=true;return slots[i].submit();
        }
        if(bound<Capacity){
            cudaStreamCaptureStatus status;
            auto err=cudaStreamIsCapturing(s,&status);
            if(err!=cudaSuccess)return err;
            if(status==cudaStreamCaptureStatusNone){
                err=slots[bound].bind(d,s,key,emit);
                if(err!=cudaSuccess)return err;
                ++captures;ran=true;
                return slots[bound++].submit();
            }
        }
        ++misses;
        emit(s);
        return cudaGetLastError();
    }
};
}}
