#pragma once
#include "p60_state_vectors.cuh"
// Include with FieldMemory, FieldWeights, conv_view and ordered_delta.
namespace p60 { namespace fast {
// Two warps read the live FP32 matrix while two form normalized Q,K
// and two turn the independent value and time projections into updates.
// Only the first pair crosses the long recurrence. All other producers
// have a single join and own disjoint history/output addresses.
template<bool Pair=false>
static __global__ void stage_state(FieldMemory<4> *p,const FieldWeights<4> *w,
                                   float eps,float factor,float scale){
    using Layout=StateVectors<8,Pair>;
    const unsigned t=threadIdx.x,lane=t&31,warp=t>>5;
    const unsigned head=blockIdx.x%8,part=blockIdx.x/8,sub=t&3;
    const int position=128*head+16*part+(t>>2);
    __shared__ float4 keys[32],queries[32];
    __shared__ float values[16],gate,prior;
    float2 state[16];
    if(warp<2){
        Layout::load(p->state,position,sub,state);
    }else if(warp<4){
        const bool key=warp==3;
        const int tile=32*(head%4+4*key)+lane;
        const auto v=conv_view(tile,(const float4*)p->history,(const float4*)p->y,(const float4*)w->conv);
        float sum=0.f;sum+=v.x*v.x+v.y*v.y+v.z*v.z+v.w*v.w;
        const float r=rsqrtf(sum_xor<32>(sum)/128+eps);
        const float4 normalized=make_float4((r*v.x)*factor,(r*v.y)*factor,(r*v.z)*factor,(r*v.w)*factor);
        (key?keys:queries)[lane]=normalized;
        if(!part && head<4){
            reinterpret_cast<float4*>(p->active)[tile]=v;
            reinterpret_cast<float4*>(key?p->k:p->q)[tile%128]=normalized;
        }
    }else if(warp==4 && lane<16){
        const int i=1024+128*head+16*part+lane;
        auto *history=p->history+3*i;
        const float a=history[0],b=history[1],c=history[2],y=p->y[i];
        const float v=conv_channel(a,b,c,y,reinterpret_cast<const float4*>(w->conv)[i]);
        history[0]=b;history[1]=c;history[2]=y;
        p->active[i]=v;values[lane]=v;
    }else if(t==160){
        const float g=gate_softplus(p->y[3080+head]+w->bias[head])*w->alpha[head];
        const float beta=1.f/(1.f+expf(-p->y[3072+head]));
        gate=expf(g);prior=beta;
        if(!part){p->g[head]=g;p->beta[head]=beta;}
    }
    __syncthreads();
    if(warp>=2)return;
    auto *k=reinterpret_cast<const float2*>(keys),*q=reinterpret_cast<const float2*>(queries);
    float2 dot{};
    #pragma unroll
    for(int j=0;j<16;++j){
        const auto key=k[sub+4*j];
        dot.x+=state[j].x*key.x;
        dot.y+=state[j].y*key.y;
    }
    dot.x=sum_xor<4>(dot.x);dot.y=sum_xor<4>(dot.y);
    const float decay=gate,delta=(values[t/4]-decay*(dot.x+dot.y))*prior;
    dot={};
    #pragma unroll
    for(int j=0;j<16;++j){
        const auto key=k[sub+4*j],query=q[sub+4*j];
        state[j].x=ordered_delta<1>(state[j].x,key.x,decay,delta);
        state[j].y=ordered_delta<1>(state[j].y,key.y,decay,delta);
        dot.x+=state[j].x*query.x;
        dot.y+=state[j].y*query.y;
        Layout::store(p->state,position,sub,j,state);
    }
    dot.x=sum_xor<4,true>(dot.x);
    dot.y=sum_xor<4,true>(dot.y);
    if(!sub)p->attention[position]=(dot.x+dot.y)*scale;
}
}}
