#pragma once
#include "p60_kernels.cuh"
namespace p60 {namespace math {
using kernels::sum32;
static __device__ __forceinline__ void accumulate4(uint2 w,float4 x,float4 &a){
    half2 l=__halves2half2(__ushort_as_half(w.x&65535u),__ushort_as_half(w.x>>16));
    half2 u=__halves2half2(__ushort_as_half(w.y&65535u),__ushort_as_half(w.y>>16));
    a.x=__fmaf_rn(__low2float(l),x.x,a.x);a.y=__fmaf_rn(__high2float(l),x.y,a.y);
    a.z=__fmaf_rn(__low2float(u),x.z,a.z);a.w=__fmaf_rn(__high2float(u),x.w,a.w);
}
template<bool Two>
static __device__ __forceinline__ float product(const half *w,const float *x,int width){
    const auto *v=reinterpret_cast<const uint2*>(w);
    const auto *u=reinterpret_cast<const float4*>(x);
    int j=threadIdx.x&31,n=width/4;
    float4 a{};
    if constexpr(Two){
        for(;j+32<n;j+=64){
            uint2 w0=__ldg(v+j),w1=__ldg(v+j+32);
            float4 x0=__ldg(u+j),x1=__ldg(u+j+32);
            accumulate4(w0,x0,a);accumulate4(w1,x1,a);
        }
    }
    for(;j<n;j+=32)accumulate4(__ldg(v+j),__ldg(u+j),a);
    return sum32((a.x+a.z)+(a.y+a.w));
}
template<bool Two>
static __global__ void linear(const half *w,const float *x,const float *bias,float *y,int cols,int rows){
    int r=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
    if(r>=rows)return;
    float z=product<Two>(w+size_t(r)*cols,x,cols);
    if(!(threadIdx.x&31))y[r]=bias?z+bias[r]:z;
}
struct Projection {
    const half *weights;
    const float *x,*bias;
    float *out;
    int columns,rows;
};
inline void multiply(Projection p,Choice c,cudaStream_t st){
    int n=(p.rows*32+c.threads-1)/c.threads;
    if(c.impl==Kernel::Vector8)linear<true><<<n,c.threads,0,st>>>(p.weights,p.x,p.bias,p.out,p.columns,p.rows);
    else linear<false><<<n,c.threads,0,st>>>(p.weights,p.x,p.bias,p.out,p.columns,p.rows);
}
}} // namespace p60::math
