#pragma once
#include "p60_kernels.cuh"
namespace p60 { namespace kernels {
// A single warp when the source has 32 raw scores. The route metadata
// and rank-wise normalization use the same convention as route_one().
static __global__ void top4_warp(const float *logit,const Slot *table,Rank *out,Rank *page){
    const int lane=threadIdx.x;
    float z=logit[32*blockIdx.x+lane];
    int ids[4];float values[4];
    bool active=true;
    #pragma unroll
    for(int j=0;j<4;++j){
        float best=max32(active?z:-CUDART_INF_F);
        best=__shfl_sync(0xffffffffu,best,0);
        unsigned winners=__ballot_sync(0xffffffffu,active && z==best);
        int which=__ffs(winners)-1;
        ids[j]=which;values[j]=best;
        if(lane==which)active=false;
    }
    float den=0.f;
    float m=values[0];
    #pragma unroll
    for(int j=0;j<4;++j){
        values[j]=expf(values[j]-m);
        den=__fadd_rn(den,values[j]);
    }
    #pragma unroll
    for(int r=0;r<4;++r)if(lane==r){
        int id=ids[r];
        Rank entry{id,values[r]/den,table[id]};
        out[blockIdx.x*4+r]=entry;
        if(page)page[blockIdx.x*4+r]=entry;
    }
}
inline bool small_raw(const RouteSpec &r){
    return r.experts==32 && r.k==4 && r.score==Score::RawThenSoftmax &&
       !r.groups && r.group==Group::Disabled && r.tie==Tie::LowerId && !r.selection_bias &&
       r.post==Post::Softmax && r.denominator_bias==0 && r.scale==1 && r.clamp==0;
}
// The order of arithmetic is identical to the 256-thread scalar norm.
// During output, publish directly to a mapped host page as well as VRAM.
template<int Size>
static __global__ void publish_rms(const float *x,const float *gamma,float *y,float eps,
                int *pos,const int *cursor,float *page){
    __shared__ float parts[8];
    constexpr int N=(Size+255)/256;
    int t=threadIdx.x;
    float input[N],weights[N],ss=0;
    #pragma unroll
    for(int r=0;r<N;++r){
        int j=t+256*r;
        if(j<Size){
            input[r]=x[j];weights[r]=__ldg(gamma+j);
            ss=__fmaf_rn(input[r],input[r],ss);
        }
    }
    float a=rsqrtf(block_value<false>(ss,parts)/Size+eps);
    #pragma unroll
    for(int r=0;r<N;++r){
        int j=t+256*r;
        if(j<Size){
            float z=(input[r]*a)*weights[r];
            y[j]=z;
            if(page)page[j]=z;
        }
    }
    if(!t && pos){
        *pos=*cursor;
        if(page)reinterpret_cast<int*>(page)[Size]=*cursor;
    }
}

}}
