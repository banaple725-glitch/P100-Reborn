#pragma once
#include <cuda_runtime.h>
namespace p60 { namespace quartet {
// Each warp owns one octet from each of four neighboring rows.
// The activation addresses for the octet are identical in all four
// groups. Weights retain their row-major layout and recurrence order.
static __device__ __forceinline__ unsigned row(unsigned t){return (t>>3)&3;}
static __device__ __forceinline__ unsigned column(unsigned t){return ((t>>5)<<3)|(t&7);}
static __device__ __forceinline__ uint4 read(const uint4 *packet,unsigned c,unsigned j){
    // The FP16 packet was produced by sibling CTAs in this same kernel.
    return __ldcg(packet+c+j*64);
}
static __device__ __forceinline__ bool finish(unsigned t,float partial,float *rows,float &sum){
    // One subtotal per logical row and octet, in original column order.
    if(!(t&7))rows[8*row(t)+(t>>5)]=partial;
    __syncthreads();
    if(t>=32)return false;
    sum=rows[t];
    sum=(sum+0.f)+0.f; // Two zero-padded high XOR stages in the original.
    #pragma unroll
    for(int i=4;i;i>>=1)sum+=__shfl_xor_sync(0xffffffffu,sum,i,8);
    return !(t&7);
}
}} // p60::quartet
