#pragma once
#include "p60_panel_math.cuh"
#include "p60_trees.cuh"
namespace p60 { namespace hc {namespace wide {
static __global__ void embed(const half *table,const int *tokens,float *residual){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int t=i/8192;
    residual[i]=__half2float(table[size_t(tokens[t])*2048+i%2048]);
}
static __global__ void rms_planes(const float4 *r,const float4 *weight,float4 *out,float eps){
    const int t=threadIdx.x,idx=blockIdx.x*512+t,w=t>>5,l=t&31;
    __shared__ float warp[16];
    const float4 a=r[idx],g=weight[idx%2048];
    float total=0.f;total+=a.x*a.x+a.y*a.y+a.z*a.z+a.w*a.w;
    total=fast::sum_xor<32>(total);
    if(l==0)warp[w]=total;
    __syncthreads();
    const float s=rsqrtf(fast::sum_xor<32>(l<16?warp[l]:0.f)/2048+eps);
    out[idx]=make_float4((s*a.x)*g.x,(s*a.y)*g.y,(s*a.z)*g.z,(s*a.w)*g.w);
}
static __global__ void reduce(const float *x,float *raw,float *lo){
    const int t=blockIdx.x,k=threadIdx.x;
    lo[t*256+k]=fast::scalar_silu(.25f*x[t*260+k]);
    if(k<4)raw[t*4+k]=.25f*x[t*260+256+k];
}
static __global__ void collapse(const float *normal,const float *gate,float *mixed){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    float s=0.f;
    #pragma unroll
    for(int plane=0;plane<4;++plane){
        int slot=i/2048*8192+plane*2048+i%2048;
        s+=normal[slot]*(1.f/(1.f+expf(-gate[slot])));
    }
    mixed[i]=.25f*s;
}
static __global__ void inject(float *residual,const float *branch,const float *raw){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float g=2.f*(1.f/(1.f+expf(-raw[i/2048])));
    residual[i]=__fmaf_rn(branch[i/8192*2048+i%2048],g,residual[i]);
}
struct Planes {
    panel::Product &gemm;
    Storage residual,normal,mixed,coef,lo,gate,raw,branch;
    int columns;
    float eps;
    explicit Planes(panel::Product &p,int n,float epsilon):gemm(p),columns(n),eps(epsilon){
        auto bind=[&](Storage &b,int count){b.reserve(gemm.lane.device,4ull*n*count);};
        bind(residual,8192);bind(normal,8192);bind(gate,8192);bind(mixed,2048);
        bind(coef,260);bind(lo,256);bind(raw,4);bind(branch,2048);
    }
    void combine(const float *gamma,const half *down,const half *up){
        const int n=columns;
        auto q=gemm.lane.stream;
        rms_planes<<<4*n,512,0,q>>>(residual.get<float4>(),reinterpret_cast<const float4*>(gamma),normal.get<float4>(),eps);
        gemm.project(down,normal.get<float>(),coef.get<float>(),260,n,8192);
        reduce<<<n,256,0,q>>>(coef.get<float>(),raw.get<float>(),lo.get<float>());
        gemm.project(up,lo.get<float>(),gate.get<float>(),8192,n,256);
        collapse<<<n*8,256,0,q>>>(normal.get<float>(),gate.get<float>(),mixed.get<float>());
    }
    void add(){
        inject<<<32*columns,256,0,gemm.lane.stream>>>(residual.get<float>(),branch.get<float>(),raw.get<float>());
    }
};
}}} // namespace p60::hc::wide

