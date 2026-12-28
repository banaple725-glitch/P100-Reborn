#pragma once
#include "p60_trees.cuh"
namespace p60 { namespace fast {
template<int Cache>
static __device__ __forceinline__ unsigned matrix_word(const unsigned *p){
    if constexpr(Cache==1)return __ldcg(p);
    if constexpr(Cache==2)return __ldcs(p);
    return __ldg(p);
}
// Four old independent FP32 sums for each of eight lanes map directly
// to the physical warp. The XOR tree is 16,8,4 for the original 4,2,1,
// then 2 and 1 for (part0 + part2) + (part1 + part3).
template<unsigned Hidden,unsigned Inner,int Cache=0>
static __device__ __forceinline__ void gate_row_warp(
        const unsigned *__restrict__ up,const unsigned *__restrict__ gate,
        const float2 *__restrict__ x,half *out,unsigned id,unsigned row,
        Act op,float limit) {
    static_assert(Hidden%64==0);
    const unsigned lane=threadIdx.x&31;
    const unsigned first=(id*Inner+row)*(Hidden/2);
    float u=0.f,g=0.f;
    #pragma unroll 8
    for(unsigned j=lane;j<Hidden/2;j+=32){
        const unsigned a=matrix_word<Cache>(up+first+j),b=matrix_word<Cache>(gate+first+j);
        const float2 f=__ldg(x+j);
        const float2 w=to_floats(a),z=to_floats(b);
        mad(u,w.x,f.x); mad(g,z.x,f.x);
        mad(u,w.y,f.y); mad(g,z.y,f.y);
    }
    u=sum_xor<32,true>(u);
    g=sum_xor<32,true>(g);
    if(!lane)out[row]=__float2half_rn(op==Act::SiluClamp?
            silu_mul_clamp(g,u,limit):u*scalar_silu(g));
}

// The dedicated scatter layout encodes (rank, id) in each slot.
template<unsigned H,unsigned I,int Cache>
static __global__ void owner_slots(const half *up,const half *gate,const float *x,
        const int *ids,half *out,Act op,float limit){
    unsigned slot=blockIdx.y;
    int code=ids[slot];
    if(code==-1)return;
    unsigned row=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    gate_row_warp<H,I,Cache>(reinterpret_cast<const unsigned*>(up),reinterpret_cast<const unsigned*>(gate),
        reinterpret_cast<const float2*>(x),out+slot*I,code&65535,row,op,limit);
}
}} // p60::fast
