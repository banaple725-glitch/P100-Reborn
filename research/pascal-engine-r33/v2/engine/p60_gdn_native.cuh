#pragma once
// SM60, FP16 matrices. The reduction order and operand conversions form the kernel ABI.
#include "p60_trees.cuh"
namespace p60 { namespace fast {
static __device__ __forceinline__ float gate_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}
static __device__ __forceinline__ float conv_channel(
        float a, float b, float d, float e, float4 w) {
    float sum = 0.0f;
    sum += a * w.x;
    sum += b * w.y;
    sum += d * w.z;
    sum += e * w.w;
    return scalar_silu(sum + 0.0f);
}

static __device__ __forceinline__ float4 conv_tile(
        int tile, float4 * history, const float4 * input, const float4 * weights) {
    auto * h = history + 3 * tile;
    const float4 h0 = h[0], h1 = h[1], h2 = h[2], e = input[tile];
    const auto * w = weights + 4 * tile;
    const float4 x = make_float4(
        conv_channel(h0.x, h0.y, h0.z, e.x, w[0]),
        conv_channel(h0.w, h1.x, h1.y, e.y, w[1]),
        conv_channel(h1.z, h1.w, h2.x, e.z, w[2]),
        conv_channel(h2.y, h2.z, h2.w, e.w, w[3]));
    h[0] = make_float4(h0.y, h0.z, e.x, h1.x);
    h[1] = make_float4(h1.y, e.y, h1.w, h2.x);
    h[2] = make_float4(e.z, h2.z, h2.w, e.w);
    return x;
}
template<int Order>
static __device__ __forceinline__ float ordered_delta(float s,float key,float decay,float delta) {
    if constexpr(Order==1) return __fmaf_rn(decay,s,__fmul_rn(key,delta));
    if constexpr(Order==2) return __fmaf_rn(key,delta,__fmul_rn(decay,s));
    return decay*s+key*delta;
}
}} // namespace p60::fast
#include "p60_r14.cuh"
#include "p60_r15.cuh"
namespace p60 { namespace fast {
// A stripe owns H queries and keys and both groups of H value heads
// addressed by those keys. The single-user cache holds the FP32 history
// and state on the same device as their only reader during decode.
template<int H> struct alignas(16) FieldMemory {
    static_assert(H>0 && H<=16);
    static constexpr int Width=H*128, Rows=Width*6+4*H;
    float history[Width*4*3],state[2*Width*128];
    float y[Rows],active[Width*4],q[Width],k[Width];
    float g[2*H],beta[2*H],attention[Width*2];
    half2 packed[1024];
};
template<int H> struct alignas(16) FieldWeights {
    static constexpr int Width=128*H;
    float conv[16*Width],bias[2*H],alpha[2*H],scale[128];
    half matrix[FieldMemory<H>::Rows*2048];
};
template<int H>
static __global__ void field_history(FieldMemory<H> *p,const FieldWeights<H> *w,
                                      float eps,float factor){
    constexpr int D=128*H;
    const int part=blockIdx.x,t=threadIdx.x;
    if(part==4*H){
        if(t<2*H){
            p->beta[t]=1.f/(1.f+expf(-p->y[6*D+t]));
            p->g[t]=gate_softplus(p->y[6*D+2*H+t]+w->bias[t])*w->alpha[t];
        }
        return;
    }
    const int tile=part*32+t;
    float4 v=conv_tile(tile,(float4*)p->history,(const float4*)p->y,(const float4*)w->conv);
    ((float4*)p->active)[tile]=v;
    if(part<2*H){
        float sum=0.f;
        sum+=v.x*v.x+v.y*v.y+v.z*v.z+v.w*v.w;
        sum=sum_xor<32>(sum);
        const float rms=rsqrtf(sum/128+eps);
        ((float4*)(part<H?p->q:p->k))[(part%H)*32+t]=make_float4(
                (rms*v.x)*factor,(rms*v.y)*factor,(rms*v.z)*factor,(rms*v.w)*factor);
    }
}

template<int H>
static __global__ void field_recur(FieldMemory<H> *p,float scale){
    constexpr int D=128*H;
    const int t=threadIdx.x,subgroup=t&3,head=blockIdx.x%(H*2);
    const int col=(blockIdx.x/(H*2))*16+t/4;
    const int d=head*128+col,slot=d*64+subgroup;
    __shared__ float2 qr[64],kr[64];
    qr[t]=((const float2*)p->q)[(head%H)*64+t];
    kr[t]=((const float2*)p->k)[(head%H)*64+t];
    const float value=p->active[2*D+d];
    const float *g=p->g,*beta=p->beta;
    const float2 *old=(const float2*)p->state;
    float *attn=p->attention;
    float2 *state=(float2*)p->state;
    __syncthreads();
    float2 s[16], dot{};
#pragma unroll
    for(int j=0;j<16;++j) {
        const float2 * ptr=old+slot+4*j;
        s[j]=__ldcs(ptr);
        const auto key=kr[subgroup+4*j];
        dot.x+=s[j].x*key.x;
        dot.y+=s[j].y*key.y;
    }
    dot.x=sum_xor<4>(dot.x);
    dot.y=sum_xor<4>(dot.y);
    const float decay=expf(g[head]);
    const float delta=(value-decay*(dot.x+dot.y))*beta[head];
    dot={};
#pragma unroll
    for(int j=0;j<16;++j) {
        const auto key=kr[subgroup+4*j], query=qr[subgroup+4*j];
        s[j].x=ordered_delta<1>(s[j].x,key.x,decay,delta);
        s[j].y=ordered_delta<1>(s[j].y,key.y,decay,delta);
        dot.x+=s[j].x*query.x;
        dot.y+=s[j].y*query.y;
        __stcs(state+slot+4*j,s[j]);
    }
    dot.x=sum_xor<4,true>(dot.x);
    dot.y=sum_xor<4,true>(dot.y);
    if(!subgroup) attn[d]=(dot.x+dot.y)*scale;
}

template<int H>
static __global__ void field_output(const FieldMemory<H> *p,const FieldWeights<H> *weights,
                                     half2 *page,int first,float eps,const uint4 *received=nullptr){
    if(blockIdx.x>=2*H){
        // The owner's first H complete outputs in each of two 16-head bands stay local.
        const unsigned j=(blockIdx.x-2*H)*32+threadIdx.x;
        constexpr int own=16*H;
        const unsigned index=j+own+(j>=256-own?own:0);
        reinterpret_cast<uint4*>(page)[index]=__ldcv(received+index);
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
