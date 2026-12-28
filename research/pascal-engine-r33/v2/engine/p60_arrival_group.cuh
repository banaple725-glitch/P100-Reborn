#pragma once
#include "p60_arrival_edges.cuh"
namespace p60 { namespace backend {
// A stable set of worker events. The host submits every corresponding
// record before starting this single-device graph. Its stream cannot
// advance to a consumer until all independent wait nodes have retired.
class ArrivalGroup {
    int device=-1;
    std::vector<cudaEvent_t> bound;
    cudaGraphExec_t graph=nullptr;
public:
    ArrivalGroup()=default;
    ArrivalGroup(const ArrivalGroup&)=delete;
    ArrivalGroup& operator=(const ArrivalGroup&)=delete;
    ~ArrivalGroup(){
        if(!graph)return;
        int original=-1;
        if(cudaGetDevice(&original)!=cudaSuccess)return;
        if(device==original || cudaSetDevice(device)==cudaSuccess)cudaGraphExecDestroy(graph);
        if(original!=device)cudaSetDevice(original);
    }
    cudaError_t enqueue(int d,cudaStream_t st,const cudaEvent_t *events,size_t n){
        if(!n || !events)return cudaErrorInvalidValue;
        if(!graph){
            cudaGraph_t nodes=nullptr;
            auto rc=cudaGraphCreate(&nodes,0);
            if(rc!=cudaSuccess)return rc;
            rc=arrivals(nodes,events,n,nullptr,0);
            if(rc==cudaSuccess)rc=cudaGraphInstantiate(&graph,nodes,0);
            cudaGraphDestroy(nodes);
            if(rc!=cudaSuccess)return rc;
            device=d;
            bound.assign(events,events+n);
        }else{
            if(d!=device || bound.size()!=n)return cudaErrorInvalidValue;
            for(size_t i=0;i<n;++i)if(events[i]!=bound[i])return cudaErrorInvalidValue;
        }
        return cudaGraphLaunch(graph,st);
    }
};
}}
