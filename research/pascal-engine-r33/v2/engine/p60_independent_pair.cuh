#pragma once
#include <cuda_runtime.h>
#include <cstddef>
namespace p60 { namespace graph {
// Specialization of the three-kernel region A; B; C(A,B). Only apply
// when A and B touch disjoint live outputs and no other writer or reader
// may observe those buffers before C. Captured single-device kernels only.
template<class Status,class Require>
void pair_before_join(cudaGraph_t g,Status check,Require require){
    size_t total=0;
    check(cudaGraphGetNodes(g,nullptr,&total));require(total==3);
    cudaGraphNode_t nodes[3]{};
    size_t n=1;
    check(cudaGraphGetRootNodes(g,nodes,&n));require(n==1 && nodes[0]);
    for(int i=0;i<3;i++){
        cudaGraphNodeType type;
        check(cudaGraphNodeGetType(nodes[i],&type));
        require(type==cudaGraphNodeTypeKernel);
        if(i<2){
            n=1;
            check(cudaGraphNodeGetDependentNodes(nodes[i],nodes+i+1,&n));
            require(n==1 && nodes[i+1]);
        }
    }
    check(cudaGraphAddDependencies(g,nodes,nodes+2,1));
    check(cudaGraphRemoveDependencies(g,nodes,nodes+1,1));
}
}}
