#pragma once
#include "p60_trees.cuh"

namespace p60 { namespace bank {
// One original rank, eight lanes per output. The four half2 chains,
// their conversion points and the XOR order are part of the numeric ABI.
// Both indexed resident weights and compact physical slot pages use it.
template<int Width>
static __device__ __forceinline__ float down_row(const uint4 *w,const uint4 *x,unsigned lane){
    static_assert(Width%64==0,"complete octet stripes required");
    unsigned chain[4]{};
    #pragma unroll 4
    for(unsigned j=lane;j<Width/8;j+=8){
        const uint4 a=w[j],b=__ldg(x+j);
        const unsigned left[4]={a.x,a.y,a.z,a.w},right[4]={b.x,b.y,b.z,b.w};
        #pragma unroll
        for(int v=0;v<4;++v)
            asm("fma.rn.f16x2 %0, %1, %2, %0;" : "+r"(chain[v]) : "r"(left[v]),"r"(right[v]));
    }
    float sum[4];
    #pragma unroll
    for(int v=0;v<4;++v){
        half2 value=fast::unpack_pair(chain[v]);
        sum[v]=fast::sum_xor<8>(__low2float(value)+__high2float(value));
    }
    return (sum[0]+sum[2])+(sum[1]+sum[3]);
}
// The compact page holds consecutive (global rank, local expert) bytes,
// or a trailing all-ones sentinel. Grid Y stripes the active slots only.
// One coalesced FP32 span is returned to the original global rank.
template<int Hidden,int Width,int Slots,int Teams,int Rows>
static __global__ void compact_replies(const uint4 *__restrict__ weights,
        const uint4 *__restrict__ x,const unsigned short *__restrict__ slot,float *out){
    static_assert(Hidden%Rows==0 && Rows<=32 && Teams>0 && Slots%Teams==0);
    const int t=threadIdx.x,first=blockIdx.x*Rows;
    __shared__ float values[Rows];
    #pragma unroll 1
    for(int s=blockIdx.y;s<Slots;s+=Teams){
        const unsigned pair=slot[s];
        if(pair==65535u)break;
        const auto *w=weights+((pair&255u)*Hidden+first+t/8)*(Width/8);
        const float v=down_row<Width>(w,x+s*(Width/8),t&7);
        if(!(t&7))values[t/8]=v;
        __syncthreads();
        if(t<Rows)out[(pair>>8)*Hidden+first+t]=values[t];
        if(s+Teams<Slots)__syncthreads();
    }
}
}} // namespace p60::bank
