#pragma once
#include "p60_tensor_kernels.cuh"
#include "p60_bias_projection.cuh"
namespace p60 { namespace tensor {
template<bool Two>
static __global__ void projection_page(Projection p){
    int first=blockIdx.x*(blockDim.x>>5);
    int i=first+(threadIdx.x>>5);
    float z=0.f;
    if(i<p.rows){
        z=product<Two>(p.weights+size_t(i)*p.columns,p.x,p.columns);
        if(p.bias)z+=p.bias[i];
    }
    moe::publish_rows(p.out,p.rows,first,z);
}
inline void send_projection(Projection p,Choice c,cudaStream_t st){
    int blocks=(p.rows*32+c.threads-1)/c.threads;
    if(c.impl==Kernel::Vector8)projection_page<true><<<blocks,c.threads,0,st>>>(p);
    else projection_page<false><<<blocks,c.threads,0,st>>>(p);
}
}} // p60::tensor
