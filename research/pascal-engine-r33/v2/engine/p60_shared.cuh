#pragma once
// SM60, FP16 matrices. The reduction order and operand conversions form the kernel ABI.
#include "p60_trees.cuh"
#include "p60_shared_packet.cuh"
namespace p60 { namespace fast {
template<int W, int Stride>
__device__ __forceinline__ float fold_two(float a,float b) {
    bool hi=(threadIdx.x & Stride)!=0;
    float partner=__shfl_xor_sync(0xffffffff,hi?a:b,Stride,W);
    return hi ? partner+b : a+partner;
}
template<int W>
__device__ __forceinline__ float fold_four(float a,float b,float c,float d) {
    static_assert(W==8 || W==16 || W==32);
    float left=fold_two<W,W/2>(a,b);
    float right=fold_two<W,W/2>(c,d);
    float partial=fold_two<W,W/4>(left,right);
    #pragma unroll
    for(int k=W/8;k>0;k>>=1) partial+=__shfl_xor_sync(0xffffffff,partial,k,W);
    return partial;
}
template<int W>
__device__ __forceinline__ float reduce_quads(float a,float b,float c,float d){
    // lanes 0,W/4,W/2,3W/4 hold the original a,c,b,d subtrees.
    float t=fold_four<W>(a,b,c,d);
    t+=__shfl_xor_sync(0xffffffff,t,W/4,W);
    t+=__shfl_xor_sync(0xffffffff,t,W/2,W);
    return t;
}
// Keep the 256 original FP32 accumulator chains per output. Adjacent
// histories share a 16-byte activation and one 8-byte half-weight transaction.
template<int Width>
static __device__ __forceinline__ void gate_pair_rows(unsigned tile,const half2 *__restrict__ up,const half2 *__restrict__ gate,
        const float2 *__restrict__ input,float *output,Act op,float limit,half *packet=nullptr) {
    constexpr int lanes=128,stride=Width/4;
    static_assert(Width%(4*lanes)==0);
    const int t=threadIdx.x,first=tile*2;
    const auto *x=reinterpret_cast<const float4*>(input);
    const auto *u=reinterpret_cast<const uint2*>(up)+first*stride;
    const auto *g=reinterpret_cast<const uint2*>(gate)+first*stride;
    float even[4]={},odd[4]={};
    #pragma unroll
    for(int i=t;i<stride;i+=lanes) {
        const float4 a=x[i];
        const uint2 w[4]={u[i],u[i+stride],g[i],g[i+stride]};
        #pragma unroll
        for(int j=0;j<4;j++) {
            const float2 b=__half22float2(unpack_pair(w[j].x));
            const float2 c=__half22float2(unpack_pair(w[j].y));
            mad(even[j],b.x,a.x);
            mad(even[j],b.y,a.y);
            mad(odd[j],c.x,a.z);
            mad(odd[j],c.y,a.w);
        }
    }
    const float lo=fold_four<16>(even[0],even[1],even[2],even[3]);
    const float hi=fold_four<16>(odd[0],odd[1],odd[2],odd[3]);
    __shared__ float partial[4][8];
    // Subgroups 0,1,2,3 have up0, gate0, up1, gate1. Finish the
    // original last bit of each warp using its adjacent odd partner.
    if(!(t&3))partial[(t>>2)&3][t>>4]=__fadd_rn(lo,hi);
    __syncthreads();
    if(t<32){
        float total=partial[t>>3][t&7];
        total+=0.f;total+=0.f;
        total=sum_xor<8,true>(total);
        const float other=__shfl_xor_sync(0xffffffffu,total,8);
        if(!(t&15))shared_value(output,packet,first+(t>>4),op==Act::SiluClamp?
            silu_mul_clamp(other,total,limit):total*scalar_silu(other));
    }
}
template<int Width>
static __global__ void gate_up_adjacent(const half2 *__restrict__ up,const half2 *__restrict__ gate,
        const float2 *__restrict__ input,float *output,Act op,float limit) {
    gate_pair_rows<Width>(blockIdx.x,up,gate,input,output,op,limit);
}
}} // namespace p60::fast
