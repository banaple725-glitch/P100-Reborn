#pragma once
namespace p60 { namespace fast {
// Single token, four real taps. History is stored channel-major in FP32.
// Reproduce the two half2 lane products and their FP32 reductions, including
// the reference warp's zero operands. The read barrier permits in-place shifts.
template<int Dil,int Threads>
static __global__ void history_fir4(const float *history,const float *input,
                                   const half2 *weights,float *next,float *dst,
                                   const float *gated,const float *residual,
                                   float *post,float *trace_silu=nullptr){
    constexpr int H=3*Dil;
    constexpr int N=Threads*H;
    __shared__ float history_tile[N+1];
    const int t=threadIdx.x;
    const int c=blockIdx.x*Threads+t;
    const int offset=blockIdx.x*N;
    const float x=input[c];
    const half2 w0=weights[c*2],w1=weights[c*2+1];
    #pragma unroll
    for(int i=t;i<N;i+=Threads)history_tile[i]=history[offset+i];
    __syncthreads();
    const float *old=history_tile+H*t;
    half2 sum0=__float2half2_rn(0.f),sum1=__float2half2_rn(0.f);
    sum0+=w0*__floats2half2_rn(old[0],old[Dil]);
    sum1+=w1*__floats2half2_rn(old[2*Dil],x);
    float p0=__low2float(sum0)+__high2float(sum0);
    float p1=__low2float(sum1)+__high2float(sum1);
    #pragma unroll
    for(int step=16;step>1;step/=2){p0+=0.f;p1+=0.f;}
    // The old array is no longer read from global memory.
    #pragma unroll
    for(int i=t;i<N;i+=Threads){
        if(i%H!=H-1)next[offset+i]=history_tile[i+1];
    }
    next[H*c+H-1]=x;
    const float z=p0+p1;
    if(dst)dst[c]=z;
    if(post){
        // Match the two distinct ADD nodes. Keep the reciprocal multiply
        // in SiLU from contracting into the first residual addition.
        const float silu=z/(1.f+expf(-z));
        if(trace_silu)trace_silu[c]=silu;
        post[c]=__fadd_rn(residual[c],__fadd_rn(gated[c],silu));
    }
}
}}
