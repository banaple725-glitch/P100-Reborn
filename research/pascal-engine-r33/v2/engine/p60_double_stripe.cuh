#pragma once
#include "p60_trees.cuh"
namespace p60 { namespace fast {
// 64 neighboring lanes each own two rows in the original four-row tile.
// The activation and column address are shared, the half2 chains are not.
// Keep the eight exact MMVF subgroup results in four adjacent banks.
static __global__ void double_stripe_2048(const uint4 *__restrict__ w,
                     const uint4 *__restrict__ x,float *__restrict__ y){
    const unsigned t=threadIdx.x,g=t>>6,col=t&63,first=4*blockIdx.x+2*g;
    __shared__ float2 pairs[2][8];
    half2 accum[2][4]{};
    #pragma unroll
    for(int step=0;step<4;++step){
        const int k=64*step+col;
        const uint4 v=__ldg(x+k);
        const uint32_t p[4]={v.x,v.y,v.z,v.w};
        #pragma unroll
        for(int row=0;row<2;++row){
            const uint4 z=__ldcs(w+256*(first+row)+k);
            const uint32_t a[4]={z.x,z.y,z.z,z.w};
            #pragma unroll
            for(int i=0;i<4;++i)accum[row][i]+=unpack_pair(a[i])*unpack_pair(p[i]);
        }
    }
    float part[2];
    #pragma unroll
    for(int j=0;j<2;++j){
        float r[4];
        #pragma unroll
        for(int i=0;i<4;++i){
            const auto a=accum[j][i];
            r[i]=sum_xor<8>(__low2float(a)+__high2float(a));
        }
        part[j]=((r[0]+r[2])+(r[1]+r[3]))+0.f;
    }
    if(!(col&7))pairs[g][col>>3]=make_float2(part[0],part[1]);
    __syncthreads();
    if(t<32){
        const unsigned row=t>>3;
        const float2 z=pairs[row>>1][t&7];
        const float out=sum_xor<8>((row&1)?z.y:z.x);
        if(!(t&7))y[4*blockIdx.x+row]=out;
    }
}
}} // p60::fast
