#pragma once
#include "p60_shared.cuh"
#include "p60_kernels.cuh"
namespace p60 { namespace fast {
// The FP32 router and scalar modulator have 256 original chains. Two contiguous
// inputs update one chain, then warp totals are combined with 24 zero leaves.
template<int H>
static __global__ void original_logits(const float2 *__restrict__ matrix,const float2 *__restrict__ x,
                                      float *y) {
    static_assert(H%512==0);
    const unsigned t=threadIdx.x;
    const float2 *w=matrix+blockIdx.x*(H/2);
    float v=0;
    #pragma unroll
    for(int j=t;j<H/2;j+=256){
        const float2 a=w[j],b=x[j];
        mad(v,a.x,b.x);
        mad(v,a.y,b.y);
    }
    v=sum_xor<32,true>(v);
    __shared__ float partial[8];
    if(!(t&31))partial[t>>5]=v;
    __syncthreads();
    if(t<32){
        const float total=sum_xor<32,true>(t<8?partial[t]:0.f);
        if(!t)y[blockIdx.x]=total;
    }
}
// Match the shared branch of r22_half_down. This tree is different from
// slot_rows even for an identical 512 x 2048 matrix.
template<int Inner,class Input=float2>
static __global__ void shared_tail(const uint4 *__restrict__ w,const Input *__restrict__ x,
                                   float *out,const Rank *rank=nullptr,int device=-1){
    // In a multi-column prompt the selected down matrix uses the same
    // 256 logical half2 lanes as a shared down matrix. Only the gated
    // inputs have already been rounded while storing the routed plane.
    if constexpr(std::is_same_v<Input,half2>){
        const unsigned r=blockIdx.y;
        auto slot=rank[r].slot;
        if(device!=slot.device)return;
        w+=(slot.byte_offset/sizeof(uint4))+2u*2048*Inner/8;
        x+=r*(Inner/2);
        out+=r*2048;
    }
    static_assert(Inner==512);
    unsigned t=threadIdx.x,lane=t&31,row=blockIdx.x*4+t/32;
    float group[2];
    #pragma unroll
    for(int j=0;j<2;j++){
        const unsigned col=lane+32*j;
        const uint4 a=w[row*64+col];
        const unsigned words[]={a.x,a.y,a.z,a.w};
        float v[4];
        #pragma unroll
        for(int p=0;p<4;p++){
            const Input y=x[col*4+p];
            half2 v2;
            if constexpr(std::is_same_v<Input,half2>)v2=y;
            else v2=__floats2half2_rn(y.x,y.y);
            const half2 h=half2{}+unpack_pair(words[p])*v2;
            v[p]=sum_xor<8>(__low2float(h)+__high2float(h));
        }
        group[j]=((v[0]+v[2])+(v[1]+v[3]))+0.f;
    }
    float value=group[0]+group[1];
    value+=__shfl_xor_sync(0xffffffff,value,16);
    value+=__shfl_xor_sync(0xffffffff,value,8);
    if(!lane)out[row]=value;
}
}} // namespace p60::fast

