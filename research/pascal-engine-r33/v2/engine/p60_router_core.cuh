#pragma once
#include <cuda_runtime.h>
namespace p60 { namespace fast {
// Adjacent pairs in the existing FP32 matrix become separate accumulators.
// Finish the low-bit levels in registers, retaining the 32-lane tree and
// the zero padding of the eight warp results.
template<int N,bool Streaming,bool Publish=false,bool PairedPage=false>
static __global__ void router_columns(const float4 *__restrict__ weights,
                                      const float4 *__restrict__ input,float *scores,float4 *page=nullptr){
    static_assert(N==2 || N==4);
    constexpr int group=32/N;
    const unsigned t=threadIdx.x;
    const auto *w=weights+blockIdx.x*512;
    float v[N]={};
    #pragma unroll
    for(int k=0;k<4;k++){
        #pragma unroll
        for(int j=0;j<N;j+=2){
            const unsigned index=k*128+t*(N/2)+j/2;
            const float4 a=Streaming?__ldcs(w+index):__ldg(w+index);
            const float4 x=__ldg(input+index);
            if constexpr(Publish)if(blockIdx.x==k){
                if constexpr(PairedPage){
                    static_assert(N==2);
                    const unsigned lane=index&31;
                    const bool high=lane>=16;
                    const float a=__shfl_xor_sync(0xffffffffu,high?x.x:x.z,16);
                    const float b=__shfl_xor_sync(0xffffffffu,high?x.y:x.w,16);
                    const unsigned slot=(index&~31u)+2*(lane&15u)+unsigned(high);
                    page[slot]=high?make_float4(a,b,x.z,x.w):make_float4(x.x,x.y,a,b);
                }else page[index]=x;
            }
            v[j]+=a.x*x.x;v[j]+=a.y*x.y;
            v[j+1]+=a.z*x.z;v[j+1]+=a.w*x.w;
        }
    }
    #pragma unroll
    for(int d=group/2;d;d/=2){
        #pragma unroll
        for(int j=0;j<N;j++)v[j]+=__shfl_xor_sync(0xffffffffu,v[j],d,group);
    }
    #pragma unroll
    for(int d=N/2;d;d/=2){
        #pragma unroll
        for(int j=0;j<d;j++)v[j]+=v[j+d];
    }
    __shared__ float leaves[8];
    if(t%group==0)leaves[t/group]=v[0];
    __syncthreads();
    if(t<32){
        float total=t<8?leaves[t]:0.f;
        #pragma unroll
        for(int d=16;d;d>>=1)total+=__shfl_xor_sync(0xffffffffu,total,d,32);
        if(!t)scores[blockIdx.x]=total;
    }
}
}}
