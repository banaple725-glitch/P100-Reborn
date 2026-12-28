#pragma once
// SM60, FP16 matrices. The reduction order and operand conversions form the kernel ABI.
#include "p60_registry.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cfloat>
#include <type_traits>
namespace p60 { namespace fast {
static __device__ __forceinline__ void mad(float &acc,float w,float x){acc+=w*x;}
static __device__ __forceinline__ float scalar_silu(float x){return x/(1.0f+expf(-x));}
static __device__ __forceinline__ float silu_mul_clamp(float gate,float up,float limit){
    return scalar_silu(fminf(gate,limit))*fmaxf(fminf(up,limit),-limit);
}
template<int N,bool LaneZero=false>
static __device__ __forceinline__ float sum_xor(float x){
    static_assert(N>0 && N<=32 && (N&(N-1))==0);
    #pragma unroll
    for(int i=N/2;i;i>>=1)x+=__shfl_xor_sync(0xffffffffu,x,i,N);
    return x;
}
template<int N>
static __device__ __forceinline__ float max_xor(float x){
    #pragma unroll
    for(int i=N/2;i;i>>=1)x=fmaxf(x,__shfl_xor_sync(0xffffffffu,x,i,N));
    return x;
}
static __device__ half2 unpack_pair(unsigned value) {
    return __half2_raw{static_cast<unsigned short>(value), static_cast<unsigned short>(value >> 16)};
}
static __device__ __forceinline__ float2 to_floats(unsigned word) {
    float bottom,top;
    asm("{ .reg .b16 a,b; mov.b32 {a,b}, %2; cvt.f32.f16 %0,a; cvt.f32.f16 %1,b; }"
        : "=f"(bottom), "=f"(top) : "r"(word));
    return make_float2(bottom,top);
}
}} // namespace p60::fast
