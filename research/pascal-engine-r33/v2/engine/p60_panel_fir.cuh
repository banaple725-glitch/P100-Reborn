#pragma once
#include "p60_panel_math.cuh"

namespace p60 {namespace panel {
// [channel][history] followed by [time][channel] -> [channel][time][tap].
// The delayed input of every column is already known. Do not round the
// outgoing recurrent history even though GEMM accepts half operands.
template<int Dilation,int Taps>
static __global__ void unfold(const float *old,const float *x,half *patch,float *next,int channels,int width){
    constexpr int h=Dilation*(Taps-1);
    int index=blockIdx.x*blockDim.x+threadIdx.x;
    if(index>=channels*width)return;
    int t=index%width,c=index/width;
    #pragma unroll
    for(int j=0;j<Taps;++j){
        int pos=t+j*Dilation;
        const float v=pos<h?old[c*h+pos]:x[(pos-h)*channels+c];
        patch[index*Taps+j]=__float2half_rn(v);
    }
    for(int j=t;j<h;j+=width){
        const int pos=width+j;
        next[c*h+j]=pos<h?old[c*h+pos]:x[(pos-h)*channels+c];
    }
}
static __global__ void activate_add(const float *channels_first,const float *gate,float *residual,float *saved,
                                   int channels,int width){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=channels*width)return;
    const float z=channels_first[i%channels*width+i/channels];
    const float y=z/(1.f+expf(-z));
    if(saved)saved[i]=y;
    residual[i]=__fadd_rn(residual[i],__fadd_rn(gate[i],y));
}

template<int Dilation,int Taps> class CausalRows {
    const int channels,n;
    Storage patches,product,next,record;
public:
    CausalRows(int device,int c,int width,bool trace):channels(c),n(width){
        require(c>0 && width>0,"causal panel width");
        patches.reserve(device,2ull*c*width*Taps);
        product.reserve(device,4ull*c*width);
        next.reserve(device,4ull*c*Dilation*(Taps-1));
        if(trace)record.reserve(device,product.bytes);
    }
    const float *apply(Product &gemm,const float *history,const float *x,const half *weight,
                       const float *gated,float *hidden){
        auto q=gemm.lane.stream;
        unfold<Dilation,Taps><<<(n*channels+255)/256,256,0,q>>>(history,x,patches.get<half>(),next.get<float>(),channels,n);
        gemm.batched(weight,patches.get<half>(),product.get<float>(),1,n,Taps,channels);
        activate_add<<<(n*channels+255)/256,256,0,q>>>(product.get<float>(),gated,hidden,
                                            static_cast<float*>(record.p),channels,n);
        return next.get<float>();
    }
    const Storage &activation()const{return record;}
};
}} // namespace p60::panel
