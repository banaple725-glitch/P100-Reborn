#pragma once
#include <cuda_runtime.h>
namespace p60 { namespace fast {
// A 128-thread CTA emulates a 256-lane FP32 projection exactly. Work
// assigned to lane j and j+128 has separate accumulators. Keep the two
// 32-lane XOR trees and the final zero-extended eight-warp sum unchanged.
struct ScalarTile {
    const float2 *weight;
    float *output;
    static __device__ __forceinline__ float xor_sum(float v){
        #pragma unroll
        for(int d=16;d>0;d>>=1)v+=__shfl_xor_sync(0xffffffffu,v,d);
        return v;
    }
    template<int Width>__device__ __forceinline__ void project(const float2 *x)const{
        static_assert(Width%512==0);
        const unsigned t=threadIdx.x;
        __shared__ float rows[8];
        float sum[2]={};
        #pragma unroll
        for(int j=0;j<Width/2;j+=256){
            #pragma unroll
            for(int u=0;u<2;++u){
                const unsigned i=j+t+128*u;
                const float2 a=x[i],w=weight[i];
                sum[u]=__fmaf_rn(w.x,a.x,sum[u]);
                sum[u]=__fmaf_rn(w.y,a.y,sum[u]);
            }
        }
        #pragma unroll
        for(int u=0;u<2;++u){
            const float v=xor_sum(sum[u]);
            if(!(t&31))rows[4*u+(t>>5)]=v;
        }
        __syncthreads();
        if(t<32){
            const float total=xor_sum(t<8?rows[t]:0.f);
            if(!t)*output=total;
        }
    }
};
}} // p60::fast
