#pragma once
#include "p60_gdn_native.cuh"
#include "p60_gate_extent.cuh"
#include "p60_state_vectors.cuh"
namespace p60 { namespace fast {
static __device__ __forceinline__ float4 conv_view(
        int tile, const float4 * history, const float4 * input, const float4 * weights) {
    auto * h = history + 3 * tile;
    const float4 h0 = h[0], h1 = h[1], h2 = h[2], e = input[tile];
    const auto * w = weights + 4 * tile;
    const float4 x = make_float4(
        conv_channel(h0.x, h0.y, h0.z, e.x, w[0]),
        conv_channel(h0.w, h1.x, h1.y, e.y, w[1]),
        conv_channel(h1.z, h1.w, h2.x, e.z, w[2]),
        conv_channel(h2.y, h2.z, h2.w, e.w, w[3]));
    return x;
}

// Two warps form all Q/K entries. Each CTA owns S columns of one V head.
// Q and K taps are shifted once only in the output kernel, never here.
template<int S,bool Early,int Columns=1,int Rows=0,bool Pair=false>
static __global__ void window_state(FieldMemory<4> *p,const FieldWeights<4> *w,float eps,float factor,float scale){
    static_assert(S==16 || S==32);
    if constexpr(Rows>0){
        static_assert(S==16);
        if(project_with_state<Rows>(reinterpret_cast<const uint4*>(w->matrix),
                        reinterpret_cast<const uint4*>(p->packed),p->y))return;
    }
    const int t=threadIdx.x,subgroup=t&3,head=blockIdx.x%8,section=blockIdx.x/8;
    static_assert(Columns==1 || Columns==8);
    const int col=section*S+t/4,d=head*128+col;
    using Physical=StateVectors<Columns,Pair>;
    static_assert(!Pair || (Columns==8 && Early));
    const int slot=Physical::index(d,0,subgroup);
    constexpr int D=512;
    __shared__ float4 qr[32],kr[32];
    __shared__ float values[S];
    __shared__ float gate,prior;
    float2 state[16];
    if constexpr(Early)Physical::load(p->state,d,subgroup,state);
    if(t<64){
        const int lane=t&31,part=head%4+(t/32)*4,tile=part*32+lane;
        const auto v=conv_view(tile,(const float4*)p->history,(const float4*)p->y,(const float4*)w->conv);
        float sum=0.f;
        sum+=v.x*v.x+v.y*v.y+v.z*v.z+v.w*v.w;
        sum=sum_xor<32>(sum);
        float rms=rsqrtf(sum/128+eps);
        float4 z=make_float4((rms*v.x)*factor,(rms*v.y)*factor,(rms*v.z)*factor,(rms*v.w)*factor);
        (t<32?qr:kr)[lane]=z;
        if(!section && head<4){
            ((float4*)p->active)[tile]=v;
            ((float4*)(t<32?p->q:p->k))[tile%128]=z;
        }
    }
    if(t<S){
        const unsigned ix=2*D+128*head+section*S+t;
        float *h=p->history+ix*3;
        const float y=p->y[ix],a=h[0],b=h[1],c=h[2];
        const float v=conv_channel(a,b,c,y,((const float4*)w->conv)[ix]);
        h[0]=b;h[1]=c;h[2]=y;
        p->active[ix]=v;values[t]=v;
    }
    if(!t){
        const float g=gate_softplus(p->y[6*D+8+head]+w->bias[head])*w->alpha[head];
        const float beta=1.f/(1.f+expf(-p->y[6*D+head]));
        gate=expf(g);prior=beta;
        if(!section){p->g[head]=g;p->beta[head]=beta;}
    }
    __syncthreads();
    const auto *keys=(const float2*)kr,*queries=(const float2*)qr;
    float2 dot{};
    #pragma unroll
    for(int j=0;j<16;++j){
        if constexpr(!Early)state[j]=__ldcs((const float2*)p->state+slot+4*Columns*j);
        const auto key=keys[subgroup+4*j];
        dot.x+=state[j].x*key.x;
        dot.y+=state[j].y*key.y;
    }
    dot.x=sum_xor<4>(dot.x);dot.y=sum_xor<4>(dot.y);
    const float decay=gate,delta=(values[t/4]-decay*(dot.x+dot.y))*prior;
    dot={};
    #pragma unroll
    for(int j=0;j<16;++j){
        const auto key=keys[subgroup+4*j], query=queries[subgroup+4*j];
        state[j].x=ordered_delta<1>(state[j].x,key.x,decay,delta);
        state[j].y=ordered_delta<1>(state[j].y,key.y,decay,delta);
        dot.x+=state[j].x*query.x;
        dot.y+=state[j].y*query.y;
        Physical::store(p->state,d,subgroup,j,state);
    }
    dot.x=sum_xor<4,true>(dot.x);
    dot.y=sum_xor<4,true>(dot.y);
    if(!subgroup)p->attention[d]=(dot.x+dot.y)*scale;
}

static __global__ void commit_out(FieldMemory<4> *p,const FieldWeights<4> *weights,half2 *page,float eps){
    constexpr int H=4,first=0;
    if(blockIdx.x>=8){
        const int tile=(blockIdx.x-8)*32+threadIdx.x;
        auto *h=(float4*)p->history+tile*3;
        const float4 h0=h[0],h1=h[1],h2=h[2],e=((const float4*)p->y)[tile];
    h[0] = make_float4(h0.y, h0.z, e.x, h1.x);
    h[1] = make_float4(h1.y, e.y, h1.w, h2.x);
    h[2] = make_float4(e.z, h2.z, h2.w, e.w);
        return;
    }
    constexpr int D=128*H;
    const float4 *attn=(const float4*)p->attention,*w=(const float4*)weights->scale,
                 *z=(const float4*)(p->y+4*D);
    const unsigned t=threadIdx.x,i=blockIdx.x*32+t;
    const float4 x=attn[i],g=z[i],norm=w[t];
    float s=0.f;s+=x.x*x.x+x.y*x.y+x.z*x.z+x.w*x.w;
    const float scale=rsqrtf(sum_xor<32>(s)/128+eps);
    #define P60_RMS(j) (scale*x.j*norm.j)*(1.0f/(1.0f+expf(-g.j)))
    const int head=first+blockIdx.x%H+16*(blockIdx.x/H);
    half2 *out=page+head*64;
    out[2*t]=__floats2half2_rn(P60_RMS(x),P60_RMS(y));
    out[2*t+1]=__floats2half2_rn(P60_RMS(z),P60_RMS(w));
    #undef P60_RMS
}
}}

namespace p60 { namespace tree {
// Original XOR16 joins 0/2 after the lane-pair add, then XOR8.
// Group numbers in each pair are (2*d) and (2*d+1) for d in [0,4).
static __global__ void collect(const float2 *__restrict__ own,const float2 *__restrict__ remote,
                               float *__restrict__ dst){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    const float2 b=__ldcv(remote+i),c=__ldcv(remote+2048+i),d=__ldcv(remote+4096+i);
    const float2 a=own[i];
    dst[i]=((a.x+c.x)+(b.x+d.x))+((a.y+c.y)+(b.y+d.y));
}

// Each original octet returns one FP32 lane after all eight half2
// iterations. No two octets are reduced on a helper.
template<unsigned Rows,unsigned Policy,bool Warp=false>
static __global__ void short_rows(const uint4 *__restrict__ w,const uint4 *__restrict__ x,
                                  float *__restrict__ dest){
    static_assert(Rows==4 || Rows==8 || Rows==16);
    const unsigned t=threadIdx.x,lane=t%16,row=blockIdx.x*Rows+t/16;
    half2 acc[4]{};
    #pragma unroll
    for(unsigned j=0;j<8;j++){
        const uint4 *key=w+row*128+16*j+lane;
        const uint4 *src=x+16*(j+(j<4?0:12))+lane;
        const uint4 a=Policy==1?__ldg(src):*src;
        const uint4 b=Policy==2?__ldg(key):__ldcs(key);
        const unsigned v[]={a.x,a.y,a.z,a.w},m[]={b.x,b.y,b.z,b.w};
        #pragma unroll
        for(int r=0;r<4;r++)acc[r]+=fast::unpack_pair(m[r])*fast::unpack_pair(v[r]);
    }
    float u[4];
    #pragma unroll
    for(int r=0;r<4;r++)u[r]=fast::sum_xor<8>(__low2float(acc[r])+__high2float(acc[r]));
    const float v=((u[0]+u[2])+(u[1]+u[3]))+0.f;
    if constexpr(Warp){
        const unsigned l=t&31u;
        float z=__shfl_sync(0xffffffffu,v,8*(l&3u));
        if(l<4)dest[blockIdx.x*2*Rows+(t>>5)*4+l]=z;
    }else{
        __shared__ float stripe[Rows*2];
        if(!(lane%8))stripe[t/8]=v;
        __syncthreads();
        if(t<2*Rows)dest[blockIdx.x*2*Rows+t]=stripe[t];
    }
}
static __device__ __forceinline__ float final_pair(float2 a,float2 b,float2 c,float2 d){
    return ((a.x+c.x)+(b.x+d.x))+((a.y+c.y)+(b.y+d.y));
}
// Only immutable FP16 QKVZ+beta/alpha. A cache hint is not a publication
// barrier. One host page is still read exactly once after the old event.
template<int Step>static __global__ void request(const uint4 *from,uint4 *x,const uint4 *w){
    const unsigned t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t<256)x[t]=__ldcv(from+t);
    asm volatile("prefetch.global.L2 [%0];"::"l"(w+2*t*Step));
}
}}
