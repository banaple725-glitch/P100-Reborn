#pragma once
#include "p60_sparse_score.cuh"
namespace p60 { namespace fast {
// Known-input index scoring. The tiled FP32 GEMM contract accumulates
// each of the 128 coordinates consecutively. A warp dot with a different
// tree can change the membership of the final selected block.
static __global__ void ordered_index(const float4 *__restrict__ query,
        const half *__restrict__ pooled,const float *__restrict__ weights,
        const SparseCursor *clock,float *scores,unsigned columns,IndexLayout layout){
    const unsigned t=threadIdx.x,l=t%32,h=t/32,base=blockIdx.x*32;
    const unsigned valid=(unsigned(clock->cell)+1)/4;
    __shared__ float q[4][128],k[32][129],dots[4][32];
    const float4 a=__ldg(query+t);
    q[h][l*4]=a.x;q[h][l*4+1]=a.y;q[h][l*4+2]=a.z;q[h][l*4+3]=a.w;
    #pragma unroll
    for(unsigned b=0;b<32;b+=4){
        const unsigned j=b+h,group=base+j;
        uint2 packed{};
        if(group<valid && group<columns){
            const unsigned row=4*group+3;
            const unsigned src=layout.cap?layout.pooled(row,l*4):2*row;
            packed=__ldg(reinterpret_cast<const uint2 *>(pooled)+32*src+l);
        }
        const float2 lo=to_floats(packed.x),hi=to_floats(packed.y);
        k[j][l*4]=lo.x;k[j][l*4+1]=lo.y;k[j][l*4+2]=hi.x;k[j][l*4+3]=hi.y;
    }
    __syncthreads();
    float s=0.f;
    #pragma unroll 16
    for(int i=0;i<128;++i)s=__fmaf_rn(k[l][i],q[h][i],s);
    dots[h][l]=fmaxf(s,0.f);
    __syncthreads();
    if(h==0 && base+l<columns){
        float v=0.f;
        #pragma unroll
        for(int i=0;i<4;++i)v=__fmaf_rn(dots[i][l],weights[i],v);
        scores[base+l]=base+l<valid?v:-INFINITY;
    }
}
}} // p60::fast
