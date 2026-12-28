#pragma once
#include <cuda_runtime.h>
#include <array>
#include <cstddef>

namespace p60 { namespace v2 {
// A single-device sequence. The caller retains the storage for the binding
// lifetime. Events involving another device stay outside the sequence.
// Rebinding is never inferred from shapes when operand addresses change.
template<class Binding>
class Replay {
    Binding key{};
    cudaGraphExec_t exec=nullptr;
    cudaStream_t stream=nullptr;
    int device=-1;
public:
    Replay()=default;
    Replay(const Replay&)=delete;
    Replay& operator=(const Replay&)=delete;
    ~Replay(){
        if(!exec)return;
        int save=-1;
        if(cudaGetDevice(&save)!=cudaSuccess)return;
        if(save==device || cudaSetDevice(device)==cudaSuccess)cudaGraphExecDestroy(exec);
        if(save!=device)cudaSetDevice(save);
    }
    bool bound()const{return exec!=nullptr;}
    bool matches(int d,cudaStream_t s,const Binding &args)const{
        return exec && device==d && stream==s && key==args;
    }
    template<class Emit>cudaError_t bind(int d,cudaStream_t s,const Binding &args,Emit emit){
        if(exec)return cudaErrorInvalidValue;
        int current=-1;
        auto rc=cudaGetDevice(&current);
        if(rc!=cudaSuccess || current!=d)return rc==cudaSuccess?cudaErrorInvalidDevice:rc;
        // No captured parent and no graph node on a foreign device.
        cudaStream_t setup=nullptr;
        rc=cudaStreamCreateWithFlags(&setup,cudaStreamNonBlocking);
        if(rc!=cudaSuccess)return rc;
        cudaGraph_t g=nullptr;
        rc=cudaStreamBeginCapture(setup,cudaStreamCaptureModeThreadLocal);
        if(rc==cudaSuccess){
            emit(setup);
            rc=cudaGetLastError();
            auto end=cudaStreamEndCapture(setup,&g);
            if(rc==cudaSuccess)rc=end;
        }
        cudaStreamDestroy(setup);
        if(rc==cudaSuccess)rc=cudaGraphInstantiate(&exec,g,0);
        if(g)cudaGraphDestroy(g);
        if(rc==cudaSuccess){key=args;stream=s;device=d;}
        return rc;
    }
    cudaError_t submit()const{
        return exec?cudaGraphLaunch(exec,stream):cudaErrorInvalidResourceHandle;
    }
};
}} // p60::v2
