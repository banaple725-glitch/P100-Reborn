#pragma once
#include <cuda_runtime.h>
#include <vector>
namespace p60 { namespace graph {
// Clone in the device context that captured the segment. Input edges are
// explicit. No copy between device pointers is accepted by this pass.
template<bool Preserve=false,class Status,class Constraint>
static cudaGraphNode_t append_linear(cudaGraph_t parent,cudaGraph_t child,
        const std::vector<cudaGraphNode_t> &upstream,size_t &total,Status check,Constraint require){
    size_t left=0,roots=1;
    check(cudaGraphGetNodes(child,nullptr,&left));
    cudaGraphNode_t here=nullptr,tail=nullptr;
    check(cudaGraphGetRootNodes(child,&here,&roots));
    require(left && roots==1 && here,"nonlinear device segment");
    while(left){
        --left;
        cudaGraphNodeType type;
        check(cudaGraphNodeGetType(here,&type));
        cudaGraphNode_t clone=nullptr;
        const auto *deps=tail?&tail:(upstream.empty()?nullptr:upstream.data());
        const size_t count=tail?1:upstream.size();
        ++total;
        if(type==cudaGraphNodeTypeKernel){
            cudaKernelNodeParams arg{};
            check(cudaGraphKernelNodeGetParams(here,&arg));
            check(cudaGraphAddKernelNode(&clone,parent,deps,count,&arg));
            if constexpr(Preserve)check(cudaGraphKernelNodeCopyAttributes(here,clone));
        }else if(type==cudaGraphNodeTypeMemcpy){
            cudaMemcpy3DParms arg{};
            check(cudaGraphMemcpyNodeGetParams(here,&arg));
            require((arg.kind==cudaMemcpyHostToDevice || arg.kind==cudaMemcpyDeviceToHost) && arg.extent.height==1 && arg.extent.depth==1 &&
                    !arg.srcArray && !arg.dstArray,"expected one-dimensional CPU relay");
            check(cudaGraphAddMemcpyNode(&clone,parent,deps,count,&arg));
        }else require(false,"unsupported device graph node");
        tail=clone;
        size_t edges=1;
        cudaGraphNode_t next=nullptr;
        check(cudaGraphNodeGetDependentNodes(here,&next,&edges));
        require(edges==(left?1:0) && (!left || next),"branched device segment");
        here=next;
    }
    return tail;
}
}}
