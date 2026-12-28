#pragma once
#include <cfloat>
namespace p60 { namespace fast {
// Two disjoint partitions of 256 entries into eight groups each.
// The eighth probability cannot be below the smallest group maximum.
// Instead of waiting for the reciprocal to do this, reduce the same
// unnormalized expf values in parallel with the original FP32 sum.
// Both bounds are actual entries. Use the exact same multiplication
// and retain all ties *after* rounding the probabilities.
static __device__ __forceinline__ float softmax_bound(float (&p)[8]){
    constexpr unsigned all=0xffffffffu;
    float top=-INFINITY;
    #pragma unroll
    for(int j=0;j<8;++j)top=max(top,p[j]);
    #pragma unroll
    for(int d=16;d;d>>=1)top=fmaxf(top,__shfl_xor_sync(all,top,d));
    float sum=0.f,largest=0.f;
    #pragma unroll
    for(int j=0;j<8;++j){
        p[j]=expf(p[j]-top);
        sum+=p[j];largest=fmaxf(largest,p[j]);
    }
    float near=largest,far=largest;
    #pragma unroll
    for(int k=0;k<5;++k){
        sum+=__shfl_xor_sync(all,sum,16>>k);
        const float a=__shfl_xor_sync(all,near,1<<k);
        const float b=__shfl_xor_sync(all,far,1<<((k+3)%5));
        near=k<2?fmaxf(near,a):fminf(near,a);
        far=k<2?fmaxf(far,b):fminf(far,b);
    }
    const float inv=1.f/sum,lower=fmaxf(near,far)*inv;
    #pragma unroll
    for(int j=0;j<8;++j){
        const float value=p[j]*inv;
        p[j]=__isnanf(value)?-FLT_MAX:value;
    }
    return __isnanf(lower)?-FLT_MAX:lower;
}
}}
