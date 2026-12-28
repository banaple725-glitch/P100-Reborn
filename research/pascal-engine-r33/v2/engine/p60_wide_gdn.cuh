#pragma once
#include "p60_wide_hc.cuh"
#include "p60_gdn_native.cuh"
namespace p60 { namespace hc {namespace wide {
// One owner of each delay line. A panel advances all its time steps in
// order, once, irrespective of how many value heads share a key.
static __global__ void causal(const float *y,const float4 *conv,float *history,float *active,int n){
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    float a=history[3*c],b=history[3*c+1],d=history[3*c+2];
    const float4 tap=conv[c];
    for(int t=0;t<n;++t){
        float v=y[t*12288+c];
        active[t*8192+c]=fast::conv_channel(a,b,d,v,tap);
        a=b;b=d;d=v;
    }
    history[c*3]=a;history[c*3+1]=b;history[c*3+2]=d;
}
static __global__ void unit(const float4 *x,float4 *a,float eps,float scale){
    int j=blockIdx.x*32+threadIdx.x;
    float4 v=x[(j/1024)*2048+j%1024];
    float s=0.f;s+=v.x*v.x+v.y*v.y+v.z*v.z+v.w*v.w;
    float rms=rsqrtf(fast::sum_xor<32>(s)/128.f+eps);
    a[j]=make_float4(rms*v.x*scale,rms*v.y*scale,rms*v.z*scale,rms*v.w*scale);
}
static __global__ void controls(const float *ba,const float *bias,const float *alpha,float *g,float *beta){
    int t=blockIdx.x,i=threadIdx.x;
    g[t*32+i]=fast::gate_softplus(ba[t*64+32+i]+bias[i])*alpha[i];
    beta[t*32+i]=1.f/(1.f+expf(-ba[t*64+i]));
}
// Eight cooperating lanes own a column. Keeping the state live across
// all time steps preserves the prompt reduction order, including rounding.
template<int Order=1>
static __global__ void recurrence(const float *qk,const float *active,const float *g,
        const float *beta,float *state,float *att,int n,float scale){
    int i=blockIdx.x*blockDim.x+threadIdx.x,d=i/8,l=i%8;
    const int head=d/128,w=(head%16)*128+l;
    float v[16];
    #pragma unroll
    for(int r=0;r<16;++r)v[r]=state[128*d+l+8*r];
    for(int t=0;t<n;++t){
        const float decay=expf(g[t*32+head]),value=active[t*8192+4096+d];
        const float *q=qk+t*4096+w,*k=q+2048;
        float dot=0.f;
        #pragma unroll
        for(int r=0;r<16;++r)dot+=v[r]*k[8*r];
        const float delta=(value-decay*fast::sum_xor<8>(dot))*beta[t*32+head];
        dot=0.f;
        #pragma unroll
        for(int r=0;r<16;++r){
            v[r]=fast::ordered_delta<Order>(v[r],k[8*r],decay,delta);
            dot+=v[r]*q[8*r];
        }
        dot=fast::sum_xor<8,true>(dot);
        if(l==0)att[t*4096+d]=dot*scale;
    }
    #pragma unroll
    for(int r=0;r<16;++r)state[128*d+l+8*r]=v[r];
}
static __global__ void gate_out(const float4 *att,const float4 *scale,const float4 *y,float4 *out,float eps){
    int i=blockIdx.x*32+threadIdx.x;
    const float4 a=att[i],g=scale[threadIdx.x],z=y[(i/1024)*3072+2048+i%1024];
    float s=0.f;s+=a.x*a.x+a.y*a.y+a.z*a.z+a.w*a.w;
    const float rms=rsqrtf(fast::sum_xor<32>(s)/128.f+eps);
    #define P60_WIDE_NORM(c) (rms*a.c*g.c)*(1.f/(1.f+expf(-z.c)))
    out[i]=make_float4(P60_WIDE_NORM(x),P60_WIDE_NORM(y),P60_WIDE_NORM(z),P60_WIDE_NORM(w));
    #undef P60_WIDE_NORM
}
struct Field {
    using Memory=fast::FieldMemory<16>;
    static constexpr size_t bytes=offsetof(Memory,y);
    Storage state,y,ba,beta,g,active,qk,att,norm;
    explicit Field(const Lane &lane,int n){
        auto bind=[&](Storage &v,int k){v.reserve(lane.device,4ull*n*k);};
        state.reserve(lane.device,bytes);
        bind(y,12288);bind(ba,64);bind(beta,32);bind(g,32);
        bind(active,8192);bind(qk,4096);bind(att,4096);bind(norm,4096);
    }
    void forward(Planes &p,const half *project,const half *control,const float4 *taps,
                 const float *bias,const float *alpha,const float4 *scale,const half *output){
        const int n=p.columns;
        const float factor=float(1.0/std::sqrt(128.0));
        auto stream=p.gemm.lane.stream;
        auto *x=p.gemm.pack(p.mixed.get<float>(),2048*n);
        p.gemm.project(project,x,y.get<float>(),12288,n,2048);
        p.gemm.project(control,x,ba.get<float>(),64,n,2048);
        auto *mem=state.get<Memory>();
        controls<<<n,32,0,stream>>>(ba.get<float>(),bias,alpha,g.get<float>(),beta.get<float>());
        causal<<<32,256,0,stream>>>(y.get<float>(),taps,mem->history,active.get<float>(),n);
        unit<<<32*n,32,0,stream>>>(active.get<float4>(),qk.get<float4>(),p.eps/128.f,factor);
        recurrence<<<256,128,0,stream>>>(qk.get<float>(),active.get<float>(),g.get<float>(),
                beta.get<float>(),mem->state,att.get<float>(),n,factor);
        gate_out<<<32*n,32,0,stream>>>(att.get<float4>(),scale,y.get<float4>(),norm.get<float4>(),p.eps);
        p.gemm.project(output,norm.get<float>(),p.branch.get<float>(),2048,n,4096);
    }
};
}}} // namespace p60::hc::wide

