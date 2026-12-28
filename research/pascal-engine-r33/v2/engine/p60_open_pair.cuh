#pragma once
#include <cuda_runtime.h>
namespace p60 { namespace graph {
// Caller proves kernels 0 and 1 have independent results and that the
// consumer is kernel 2. A single, already initialized input page becomes
// visible to other device streams at the record node.
inline cudaError_t fork_pair(cudaGraph_t g,cudaEvent_t input){
    cudaGraphNode_t h[3]{},record=nullptr;
    if(!input)return cudaErrorInvalidResourceHandle;
    size_t count=0;
    auto rc=cudaGraphGetNodes(g,nullptr,&count);
    if(rc!=cudaSuccess)return rc;
    if(count!=3)return cudaErrorInvalidValue;
    size_t n=1;
    rc=cudaGraphGetRootNodes(g,&h[0],&n);
    if(rc!=cudaSuccess)return rc;
    for(int i=0;i<3;++i){
        if(!h[i] || n!=1)return cudaErrorInvalidValue;
        cudaGraphNodeType t;
        rc=cudaGraphNodeGetType(h[i],&t);
        if(rc!=cudaSuccess)return rc;
        if(t!=cudaGraphNodeTypeKernel)return cudaErrorInvalidValue;
        if(i<2){
            rc=cudaGraphNodeGetDependentNodes(h[i],&h[i+1],&n);
            if(rc!=cudaSuccess)return rc;
        }
    }
    rc=cudaGraphAddEventRecordNode(&record,g,nullptr,0,input);
    if(rc!=cudaSuccess)return rc;
    rc=cudaGraphRemoveDependencies(g,h,h+1,1);
    if(rc!=cudaSuccess)return rc;
    const cudaGraphNode_t from[]={record,record,h[0]};
    return cudaGraphAddDependencies(g,from,h,3);
}
}}
