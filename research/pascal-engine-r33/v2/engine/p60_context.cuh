#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <cudaTypedefs.h>
#include <vector>

namespace p60 { namespace backend {
// Borrow only the primary contexts owning this program's streams. Do not
// retain, destroy, reset or enable peer access. Bind on first selection,
// after cudaSetDevice initialized the runtime for that device. The table
// and all referenced streams have the same request lifetime.
class ContextTable {
    PFN_cuCtxSetCurrent set=nullptr;
    PFN_cuCtxGetCurrent get=nullptr;
    std::vector<CUcontext> contexts;
    template<class Proc> static cudaError_t load(Proc &fn,const char *name){
        void *p=nullptr;
        cudaDriverEntryPointQueryResult result{};
        auto status=cudaGetDriverEntryPointByVersion(name,&p,12060,cudaEnableDefault,&result);
        if(status!=cudaSuccess)return status;
        if(!p || result!=cudaDriverEntryPointSuccess)return cudaErrorNotSupported;
        fn=reinterpret_cast<Proc>(p);
        return cudaSuccess;
    }
    cudaError_t bind(int d){
        if(d<0)return cudaErrorInvalidDevice;
        if(!get || !set){
            auto rc=load(set,"cuCtxSetCurrent");
            if(rc!=cudaSuccess)return rc;
            rc=load(get,"cuCtxGetCurrent");
            if(rc!=cudaSuccess)return rc;
        }
        auto rc=cudaSetDevice(d);
        if(rc!=cudaSuccess)return rc;
        if(contexts.size()<=size_t(d))contexts.resize(size_t(d)+1);
        if(get(&contexts[d])!=CUDA_SUCCESS || !contexts[d])return cudaErrorInvalidResourceHandle;
        return cudaSuccess;
    }
public:
    cudaError_t select(int d){
        if(size_t(d)>=contexts.size() || !contexts[d])return bind(d);
        return set(contexts[d])==CUDA_SUCCESS?cudaSuccess:cudaErrorInvalidResourceHandle;
    }
};
}} // p60::backend
