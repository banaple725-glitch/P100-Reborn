#pragma once
#include "p60_attention_plan.cuh"
namespace p60 { namespace attention {
struct Rotation {
    float theta,scale,initial,beta_fast,beta_slow;
    std::vector<float> frequencies(int d)const{
        const double den=std::log(double(theta));
        auto pivot=[&](double b){return d*.5*std::log(initial/(b*6.283185307179586))/den;};
        double lo=pivot(beta_fast),hi=pivot(beta_slow);
        require(lo<hi && d>0 && d%2==0 && scale>=1,"invalid YaRN rotation");
        std::vector<float> freq(d/2);
        for(int j=0;j<d/2;++j){
            double r=std::min(1.,std::max(0.,(j-lo)/(hi-lo)));
            freq[j]=float(((1.-r)+r/scale)/std::pow(double(theta),2.*j/d));
        }
        return freq;
    }
    float magnitude()const{return 1.f+.1f*std::log(scale);}
};
struct Context {
    float *qkv,*out,*partial;
    half *keys,*values;
    const int *position;
    const float *frequency,*sink;
};
static __global__ void rotate_store(Context x,int queries,int groups,int cap,float gain,bool packed){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const int head=i>>5,l=i&31,pos=*x.position;
    if(head>=queries+groups)return;
    float sn,cs;
    sincosf(x.frequency[l]*pos,&sn,&cs);sn*=gain;cs*=gain;
    auto *src=x.qkv+head*64;
    float lo=src[l],hi=src[l+32];
    float a=lo*cs-hi*sn,b=hi*cs+lo*sn;
    if(head<queries){
        src[l]=a;src[l+32]=b;
    }else{
        const auto j=(size_t(head-queries)*cap+(pos%cap))*64+l;
        const float *v=src+groups*64;
        if(packed){
            const auto pair=(j-l)/2+l;
            reinterpret_cast<half2*>(x.keys)[pair]=__floats2half2_rn(a,b);
            reinterpret_cast<half2*>(x.values)[pair]=__floats2half2_rn(v[l],v[l+32]);
        }else{
            x.keys[j]=__float2half_rn(a);x.keys[j+32]=__float2half_rn(b);
            x.values[j]=__float2half_rn(v[l]);x.values[j+32]=__float2half_rn(v[l+32]);
        }
    }
}
static __device__ __forceinline__ float submax(float a,float b){
    return a==-CUDART_INF_F?0.f:__expf(a-b);
}
template<int Warps>
static __global__ void causal_shard(Context x,int ratio,int cap,int parts,float scale){
    const int h=blockIdx.x/parts,part=blockIdx.x%parts;
    const int t=threadIdx.x,w=t>>5,l=t&31;
    int size=min(*x.position+1,cap);
    const int group=h/ratio;
    const float q0=x.qkv[h*64+l],q1=x.qkv[h*64+l+32];
    const half *k=x.keys+size_t(group)*cap*64,*v=x.values+size_t(group)*cap*64;
    float m=-CUDART_INF_F,total=0,z0=0,z1=0;
    // For a full ring all physical slots are valid. Their order does
    // not change the mask. Position-dependent rotation was applied at write.
    for(int j=part*Warps+w;j<size;j+=Warps*parts){
        int i=j*64+l;
        float a=__half2float(k[i]),b=__half2float(k[i+32]);
        float va=__half2float(v[i]),vb=__half2float(v[i+32]);
        float d=a*q0+b*q1;
        #pragma unroll
        for(int jump=16;jump;jump>>=1)d+=__shfl_xor_sync(0xffffffffu,d,jump);
        d*=scale;
        float next=fmaxf(m,d),p=__expf(d-next),old=submax(m,next);
        total=total*old+p;z0=z0*old+p*va;z1=z1*old+p*vb;m=next;
    }
    __shared__ float buf[Warps][66];
    buf[w][l]=z0;buf[w][l+32]=z1;
    if(l==0){buf[w][64]=m;buf[w][65]=total;}
    __syncthreads();
    if(w)return;
    float mx=parts==1?x.sink[h]:-CUDART_INF_F;
    #pragma unroll
    for(int u=0;u<Warps;u++)mx=fmaxf(mx,buf[u][64]);
    float den=parts==1?__expf(x.sink[h]-mx):0,lo=0,hi=0;
    #pragma unroll
    for(int u=0;u<Warps;u++){
        float factor=submax(buf[u][64],mx);
        den+=buf[u][65]*factor;lo+=buf[u][l]*factor;hi+=buf[u][l+32]*factor;
    }
    if(parts==1){
        x.out[64*h+l]=lo/den;x.out[64*h+l+32]=hi/den;
    }else{
        auto *out=x.partial+66*blockIdx.x;
        out[l]=lo;out[l+32]=hi;
        if(!l){out[64]=mx;out[65]=den;}
    }
}
static __global__ void combine_sinks(Context x,int heads,int parts){
    int h=(blockIdx.x*blockDim.x+threadIdx.x)>>5,l=threadIdx.x&31;
    if(h>=heads)return;
    auto *buf=x.partial+h*parts*66;
    float mx=x.sink[h];
    for(int p=0;p<parts;++p)mx=fmaxf(mx,buf[p*66+64]);
    float den=__expf(x.sink[h]-mx),a=0,b=0;
    for(int p=0;p<parts;++p){
        float f=submax(buf[p*66+64],mx);
        den+=buf[p*66+65]*f;a+=buf[p*66+l]*f;b+=buf[p*66+l+32]*f;
    }
    x.out[h*64+l]=a/den;x.out[h*64+l+32]=b/den;
}
}}
#include "p60_group_tiles.cuh"
namespace p60 { namespace attention {
inline void run(const Window &w,Kernel kernel,Context x,cudaStream_t st){
    int q=w.mixer.heads,ratio=q/w.mixer.kv_heads;
    if(kernel==Kernel::SinkSubgroup){
        if(w.cohort==2)subgroup<2><<<q/2*w.parts,128,0,st>>>(x,ratio,w.capacity,w.parts,w.mixer.scale);
        else if(w.cohort==4)subgroup<4><<<q/4*w.parts,128,0,st>>>(x,ratio,w.capacity,w.parts,w.mixer.scale);
        else subgroup<8><<<q/8*w.parts,128,0,st>>>(x,ratio,w.capacity,w.parts,w.mixer.scale);
    }else if(kernel==Kernel::SinkDifference || kernel==Kernel::SinkTile){
        const int grid=q/2*w.parts;
        if(kernel==Kernel::SinkDifference){
            if(w.rows==2)cohort<2,4,2,1><<<grid,128,0,st>>>(x,ratio,w.capacity,w.parts,w.mixer.scale);
            else cohort<2,4,4,1><<<grid,128,0,st>>>(x,ratio,w.capacity,w.parts,w.mixer.scale);
        }else{
            if(w.rows==2)cohort<2,4,2,2><<<grid,128,0,st>>>(x,ratio,w.capacity,w.parts,w.mixer.scale);
            else cohort<2,4,4,2><<<grid,128,0,st>>>(x,ratio,w.capacity,w.parts,w.mixer.scale);
        }
    }else if(w.cohort==2 && w.rows==4)cohort<2,4,4><<<q/2*w.parts,128,0,st>>>(x,ratio,w.capacity,w.parts,w.mixer.scale);
    else if(w.cohort==2 && w.rows==2)cohort<2,4,2><<<q/2*w.parts,128,0,st>>>(x,ratio,w.capacity,w.parts,w.mixer.scale);
    else if(w.cohort==4 && w.rows==2)cohort<4,4,2><<<q/4*w.parts,128,0,st>>>(x,ratio,w.capacity,w.parts,w.mixer.scale);
    else if(w.cohort==1 && w.rows==4)cohort<1,4,4><<<q*w.parts,128,0,st>>>(x,ratio,w.capacity,w.parts,w.mixer.scale);
    else if(w.cohort==4)cohort<4><<<q/4*w.parts,128,0,st>>>(x,ratio,w.capacity,w.parts,w.mixer.scale);
    else if(w.cohort==2)cohort<2><<<q/2*w.parts,128,0,st>>>(x,ratio,w.capacity,w.parts,w.mixer.scale);
    else if(w.cohort==1)cohort<1><<<q*w.parts,128,0,st>>>(x,ratio,w.capacity,w.parts,w.mixer.scale);
    else causal_shard<4><<<q*w.parts,128,0,st>>>(x,ratio,w.capacity,w.parts,w.mixer.scale);
    if(w.lanes){
        if(w.parts==224)merge_lanes<224><<<q,256,0,st>>>(x);
        else if(w.parts==128)merge_lanes<128><<<q,256,0,st>>>(x);
        else if(w.parts==64)merge_lanes<64><<<q,256,0,st>>>(x);
        else merge_lanes<256><<<q,256,0,st>>>(x);
    }else if(w.tree && w.parts>8)merge_cohort<<<q,256,0,st>>>(x,w.parts);
    else if(w.parts>1)combine_sinks<<<(q+3)/4,128,0,st>>>(x,q,w.parts);
}
}} // p60::attention

