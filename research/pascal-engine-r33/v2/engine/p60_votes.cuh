#pragma once
#include "p60_language.cuh"
#include "p60_vote_tree.cuh"

namespace p60 { namespace language {
constexpr int vote_width=1024;
struct TokenVote {
    __device__ Best empty()const{return {-FLT_MAX,INT_MAX};}
    __device__ Best next(Best b,int d)const{
        return {__shfl_down_sync(0xffffffffu,b.value,d),__shfl_down_sync(0xffffffffu,b.index,d)};
    }
    __device__ Best merge(Best a,Best b)const{return better(a,b);}
};
static __device__ __forceinline__ Best vote_reduce(Best x){
    return collective::elect(x,TokenVote{});
}
static __global__ void local_votes(const float *logits,int count,int first,Best *partials){
    const int t=threadIdx.x;
    Best x{-FLT_MAX,INT_MAX};
    #pragma unroll
    for(int j=0;j<4;j++){
        int row=blockIdx.x*vote_width+j*256+t;
        if(row<count)x=better(x,Best{logits[row],first+row});
    }
    x=vote_reduce(x);
    if(!t)partials[blockIdx.x]=x;
}
static __global__ void pick_shard(const Best *partials,int count,Best *out){
    Best x{-FLT_MAX,INT_MAX};
    for(int i=threadIdx.x;i<count;i+=256)x=better(x,partials[i]);
    x=vote_reduce(x);
    if(!threadIdx.x)*out=x;
}
static __global__ void finish_votes(const Best *page,int count,const int *bounds,int *out){
    Best x{-FLT_MAX,INT_MAX};
    bool invalid=false;
    for(int i=threadIdx.x;i<count;i+=256){
        const Best y=page[i];
        // The planner may assign unequal widths. Validate against the
        // intervals used by the model loader, including the final remainder.
        const int a=bounds[i],b=bounds[i+1];
        invalid|=y.index<a || y.index>=b || !isfinite(y.value);
        x=better(x,y);
    }
    const bool failed=__syncthreads_or(invalid);
    x=vote_reduce(x);
    if(!threadIdx.x)*out=failed?-1:x.index;
}
}} // p60::language
