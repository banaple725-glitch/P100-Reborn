#pragma once
#include "p60_vector_math.cuh"
namespace p60 { namespace moe {
using kernels::sum32;
using math::accumulate4;
using math::product;
// One warp completes a row. Its lane zero contributes to a contiguous
// group of FP32 results before writing device memory or the CPU relay.
static __device__ __forceinline__ void publish_rows(float *out,int rows,int first,float value){
    __shared__ float tile[32];
    int t=threadIdx.x;
    if(!(t&31))tile[t>>5]=value;
    __syncthreads();
    if(t<(blockDim.x>>5) && first+t<rows)out[first+t]=tile[t];
}
// One FP32 vector accumulator per output. Both projections consume the
// same register copy of the input and keep their own scalar FMA order.
static __device__ __forceinline__ float2 gate_product(const half *w,const float *x,int width){
    const auto *gate=reinterpret_cast<const uint2*>(w);
    const auto *up=reinterpret_cast<const uint2*>(w+width);
    const auto *values=reinterpret_cast<const float4*>(x);
    float4 a{},b{};
    #pragma unroll 4
    for(int j=threadIdx.x&31;j<width/4;j+=32){
        const uint2 left=__ldg(gate+j),right=__ldg(up+j);
        const float4 v=__ldg(values+j);
        accumulate4(left,v,a);accumulate4(right,v,b);
    }
    return make_float2(sum32((a.x+a.z)+(a.y+a.w)),sum32((b.x+b.z)+(b.y+b.w)));
}
// Both single-row decode and multi-row prefill consume the same
// interleaved biases and the same FP32 activation semantics.
static __device__ __forceinline__ float shifted_gate(float gate,float up,float alpha,float limit,float offset){
    gate=fminf(limit,gate);
    up=fminf(limit,fmaxf(-limit,up));
    return (gate/(1.f+expf(-alpha*gate)))*(up+offset);
}
struct Routed {
    const half *gate_up,*down;
    const float *gate_bias,*down_bias;
    const Rank *rank;
    const float *input;
    float *hidden,*projected,*out;
    int h,width,first,count;
    float alpha,limit,offset;
};
template<bool Two,bool Joint=false>
static __global__ void paired_rows(Routed m){
    int r=blockIdx.y,idx=m.rank[r].id-m.first;
    int i=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
    if(i>=m.width || unsigned(idx)>=unsigned(m.count))return;
    size_t row=2*(size_t(idx)*m.width+i);
    const half *w=m.gate_up+row*m.h;
    float gate,up;
    if constexpr(Joint){
        float2 y=gate_product(w,m.input,m.h);
        gate=y.x;up=y.y;
    }else{
        gate=product<Two>(w,m.input,m.h);
        up=product<Two>(w+m.h,m.input,m.h);
    }
    if(!(threadIdx.x&31)){
        m.hidden[r*m.width+i]=shifted_gate(gate+m.gate_bias[row],up+m.gate_bias[row+1],
                                               m.alpha,m.limit,m.offset);
    }
}
template<bool Two>
static __global__ void selected_rows(Routed m){
    int r=blockIdx.y,idx=m.rank[r].id-m.first;
    int i=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
    if(i>=m.h || unsigned(idx)>=unsigned(m.count))return;
    size_t row=size_t(idx)*m.h+i;
    float z=product<Two>(m.down+row*m.width,m.hidden+r*m.width,m.width);
    if(!(threadIdx.x&31))m.projected[r*m.h+i]=m.down_bias?z+m.down_bias[row]:z;
}
static __global__ void weighted(Routed m){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=m.h)return;
    float value=0;
    #pragma unroll
    for(int r=0;r<4;r++){
        Rank a=m.rank[r];
        if(unsigned(a.id-m.first)<unsigned(m.count))value=__fmaf_rn(m.projected[r*m.h+i],a.weight,value);
    }
    m.out[i]=value;
}
inline void experts(Routed m,Op op,Choice c,cudaStream_t st,bool joint){
    int rows=op==Op::GateUp?m.width:m.h;
    dim3 grid((rows*32+c.threads-1)/c.threads,4);
    if(op==Op::GateUp){
        if(joint)paired_rows<false,true><<<grid,c.threads,0,st>>>(m);
        else if(c.impl==Kernel::Vector8)paired_rows<true><<<grid,c.threads,0,st>>>(m);
        else paired_rows<false><<<grid,c.threads,0,st>>>(m);
    }else{
        if(c.impl==Kernel::Vector8)selected_rows<true><<<grid,c.threads,0,st>>>(m);
        else selected_rows<false><<<grid,c.threads,0,st>>>(m);
    }
}
// FMA order is the same as selected_rows followed by weighted. No
// cross-warp reduction, no atomics and no rank-dependent launch size.
template<bool Two,int K>
static __global__ void ordered_projection(Routed m){
    int first=blockIdx.x*(blockDim.x>>5);
    int i=first+(threadIdx.x>>5);
    float v=0.f;
    if(i<m.h){
        #pragma unroll
        for(int r=0;r<K;++r){
            Rank a=m.rank[r];
            int j=a.id-m.first;
            if(unsigned(j)<unsigned(m.count)){
                size_t row=size_t(j)*m.h+i;
                float z=product<Two>(m.down+row*m.width,m.hidden+r*m.width,m.width);
                if(m.down_bias)z+=m.down_bias[row];
                v=__fmaf_rn(z,a.weight,v);
            }
        }
    }
    publish_rows(m.out,m.h,first,v);
}
inline void merge_down(Routed m,Choice c,cudaStream_t st){
    int blocks=(m.h*32+c.threads-1)/c.threads;
    if(c.impl==Kernel::Vector8)ordered_projection<true,4><<<blocks,c.threads,0,st>>>(m);
    else ordered_projection<false,4><<<blocks,c.threads,0,st>>>(m);
}
}} // namespace p60::moe
