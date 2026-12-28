#pragma once
#include <cuda_runtime.h>
#include <vector>
namespace p60 { namespace backend {
// Gate only the consumers of the host pages. Producer graphs must be
// enqueued before the graph containing these external arrival nodes.
inline cudaError_t arrivals(cudaGraph_t graph,const cudaEvent_t *events,size_t n,
                            const cudaGraphNode_t *consumers,size_t nodes){
    std::vector<cudaGraphNode_t> incoming(nodes);
    for(size_t i=0;i<n;++i){
        cudaGraphNode_t wait=nullptr;
        auto rc=cudaGraphAddEventWaitNode(&wait,graph,nullptr,0,events[i]);
        if(rc!=cudaSuccess)return rc;
        if(!nodes)continue;
        for(auto &edge:incoming)edge=wait;
        rc=cudaGraphAddDependencies(graph,incoming.data(),consumers,nodes);
        if(rc!=cudaSuccess)return rc;
    }
    return cudaSuccess;
}
// Use only with an explicitly serial local graph followed by a single
// reducer. The sink must be unique before the event roots are attached.
inline cudaError_t join_sink(cudaGraph_t graph,const cudaEvent_t *events,size_t n){
    size_t count=0;
    auto rc=cudaGraphGetNodes(graph,nullptr,&count);
    if(rc!=cudaSuccess)return rc;
    if(!count)return cudaErrorInvalidValue;
    std::vector<cudaGraphNode_t> all(count);
    rc=cudaGraphGetNodes(graph,all.data(),&count);
    if(rc!=cudaSuccess)return rc;
    cudaGraphNode_t terminal=nullptr;
    for(auto node:all){
        size_t after=0;
        rc=cudaGraphNodeGetDependentNodes(node,nullptr,&after);
        if(rc!=cudaSuccess)return rc;
        if(!after){
            if(terminal)return cudaErrorInvalidValue;
            terminal=node;
        }
    }
    if(!terminal)return cudaErrorInvalidValue;
    return arrivals(graph,events,n,&terminal,1);
}
}} // p60::backend
