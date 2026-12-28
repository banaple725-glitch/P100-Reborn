#pragma once
#include "p60_kernels.cuh"
#include "p60_trees.cuh"

namespace p60 {namespace fast {
// Small multi-column MMVF batches use paired half accumulators before the
// FP32 inter-warp reduction. Both matrices see exactly the same FP16 input.
// An autoregressive engine can preserve this order with one vector at a time.
template<bool Shared,int H=2048,int I=512>
static __global__ void prompt_gate(const half *base,const float2 *__restrict__ x,
                                   const Rank *ranks,int device,void *out){
    static_assert(H%512==0);
    const int r=blockIdx.y,t=threadIdx.x;
    if constexpr(!Shared){
        auto slot=ranks[r].slot;
        if(slot.device!=device)return;
        base+=slot.byte_offset/sizeof(half);
    }
    auto *gate=reinterpret_cast<const half2 *>(base)+blockIdx.x*(H/2);
    auto *up=gate+size_t(H/2)*I;
    half2 g=__float2half2_rn(0.f),u=g;
    #pragma unroll
    for(int j=t;j<H/2;j+=256){
        const float2 v=x[j];
        const half2 input=__floats2half2_rn(v.x,v.y);
        g+=gate[j]*input;
        u+=up[j]*input;
    }
    float a=sum_xor<32,true>(__low2float(g)+__high2float(g));
    float b=sum_xor<32,true>(__low2float(u)+__high2float(u));
    __shared__ float2 warp[8];
    if(!(t&31))warp[t>>5]=make_float2(a,b);
    __syncthreads();
    if(t<32){
        const float2 pair=t<8?warp[t]:make_float2(0.f,0.f);
        a=sum_xor<32>(pair.x);b=sum_xor<32>(pair.y);
        if(!t){
            const float value=scalar_silu(a)*b;
            if constexpr(Shared)static_cast<float *>(out)[blockIdx.x]=value;
            else static_cast<half *>(out)[r*I+blockIdx.x]=__float2half_rn(value);
        }
    }
}
// Indexed Pascal projections use a single warp per output, including
// multi-column calls. The dense, unindexed branch above uses eight warps.
// Reuse each input pair between the two matrices before the scalar gate.
template<int H=2048,int I=512>
static __global__ void prompt_warp(const half *base,const float2 *__restrict__ x,
                                   const Rank *ranks,int device,half *out){
    const int r=blockIdx.y;
    const auto slot=ranks[r].slot;
    if(slot.device!=device)return;
    const int t=threadIdx.x,lane=t&31,row=blockIdx.x*8+(t>>5);
    const auto *gate=reinterpret_cast<const half2 *>(base+slot.byte_offset/sizeof(half))+row*(H/2);
    const auto *up=gate+(H/2)*I;
    half2 g=__float2half2_rn(0.f),u=g;
    #pragma unroll 4
    for(int j=lane;j<H/2;j+=32){
        const float2 v=x[j];
        const half2 input=__floats2half2_rn(v.x,v.y);
        g+=gate[j]*input;
        u+=up[j]*input;
    }
    float a=sum_xor<32,true>(__low2float(g)+__high2float(g));
    float b=sum_xor<32,true>(__low2float(u)+__high2float(u));
    if(!lane)out[r*I+row]=__float2half_rn(scalar_silu(a)*b);
}
}} // namespace p60::fast
