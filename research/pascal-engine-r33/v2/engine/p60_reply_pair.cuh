#pragma once
#include "p60_bank_tiles.cuh"
namespace p60 { namespace bank {
// Each octet serves two contiguous output rows. All four half2 chains
// of each output keep their original total order. Rows never share a sum.
template<int Width>
static __device__ __forceinline__ float2 reply_pair(const uint4 *w,const uint4 *x,unsigned lane){
    static_assert(Width%64==0);
    unsigned a[2][4]{};
    #pragma unroll 4
    for(unsigned j=lane;j<Width/8;j+=8){
        const uint4 b=__ldg(x+j);
        const unsigned rhs[4]={b.x,b.y,b.z,b.w};
        #pragma unroll
        for(int i=0;i<2;++i){
            const uint4 v=__ldcs(w+j+i*(Width/8));
            const unsigned lhs[4]={v.x,v.y,v.z,v.w};
            #pragma unroll
            for(int k=0;k<4;++k)
                asm("fma.rn.f16x2 %0, %1, %2, %0;" : "+r"(a[i][k]) : "r"(lhs[k]),"r"(rhs[k]));
        }
    }
    float result[2];
    #pragma unroll
    for(int i=0;i<2;++i){
        float v[4];
        #pragma unroll
        for(int k=0;k<4;++k){
            const half2 h=fast::unpack_pair(a[i][k]);
            v[k]=fast::sum_xor<8>(__low2float(h)+__high2float(h));
        }
        result[i]=(v[0]+v[2])+(v[1]+v[3]);
    }
    return make_float2(result[0],result[1]);
}
template<int Width>
static __device__ __forceinline__ void write_pair(const uint4 *w,const uint4 *x,
                                                  float *target,float2 *stage){
    const int t=threadIdx.x;
    const float2 v=reply_pair<Width>(w+2*(t>>3)*(Width/8),x,t&7);
    if(!(t&7))stage[t>>3]=v;
    __syncthreads();
    if(t<(blockDim.x>>3))reinterpret_cast<float2*>(target)[t]=stage[t];
}
template<int Hidden,int Width,int Slots,int Teams>
static __global__ void compact_pair(const uint4 *__restrict__ w,const uint4 *__restrict__ x,
                    const unsigned short *__restrict__ slot,float *out){
    static_assert(Hidden%32==0 && Slots%Teams==0);
    __shared__ float2 tile[16];
    const int first=blockIdx.x*(blockDim.x/4);
    for(int i=blockIdx.y;i<Slots;i+=Teams){
        const unsigned p=slot[i];
        if(p==65535u)break;
        write_pair<Width>(w+((p&255u)*Hidden+first)*(Width/8),x+i*(Width/8),out+(p>>8)*Hidden+first,tile);
        if(i+Teams<Slots)__syncthreads();
    }
}
}}
