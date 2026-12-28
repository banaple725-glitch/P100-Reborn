#pragma once
#include "p60_routed.cuh"
namespace p60 {namespace bank {
// All remote writers own disjoint rank rows. Wait for them before this
// grid. A mapped row may have changed since the last launch, so read it
// with cache-volatile semantics. The local row never traverses the CPU.
template<bool Weighted>
static __global__ void receive_eight(const Rank *rank,int h,int owner,const float *local,
                                    const float *mapped,const float *shared,const float *gate,float *out){
    const int i=int(blockIdx.x*blockDim.x+threadIdx.x);
    if(i>=h)return;
    float values[8];
    #pragma unroll
    for(int r=0;r<8;++r){
        const int at=r*h+i;
        values[r]=rank[r].slot.device==owner?local[at]:__ldcv(mapped+at);
    }
    float z=0;
    #pragma unroll
    for(int r=0;r<8;++r){
        if constexpr(Weighted)
            z=r?__fmaf_rn(values[r],rank[r].weight,z):__fmul_rn(values[r],rank[r].weight);
        else z=__fadd_rn(z,values[r]);
    }
    if(shared){
        const float u=gate?1.f/(1.f+expf(-gate[0])):1.f;
        z=__fadd_rn(z,__fmul_rn(u,shared[i]));
    }
    out[i]=z;
}
}}
