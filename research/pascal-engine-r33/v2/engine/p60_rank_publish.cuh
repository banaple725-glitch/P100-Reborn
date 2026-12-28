#pragma once
#include "p60_live_ranks.cuh"
#include "p60_rank.cuh"
#include "p60_rank_bound.cuh"
namespace p60 { namespace bank {
// The packet is the common [Rank[K], FP32 activation] already consumed
// by individual expert branches. One warp computes the same softmax
// and stable expert IDs. Other warps publish the current activation.
// A following stream event releases both regions together.
template<bool Early>static __global__ void publish_route(const float *logit,const Slot *map,const float4 *x,
            Rank *out,uint4 *host,int vectors,float clamp,float scale,float bias){
    static_assert(sizeof(Rank)==24);
    constexpr int words=8*sizeof(Rank)/sizeof(uint4);
    const unsigned t=threadIdx.x;
    if(t>=32){
        for(int j=t-32;j<vectors;j+=blockDim.x-32)
            reinterpret_cast<float4*>(host+words)[j]=x[j];
        return;
    }
    __shared__ fast::LiveRanks ranks;
    __shared__ uint4 row[words];
    float prob[8];
    #pragma unroll
    for(int j=0;j<8;++j)prob[j]=logit[32*j+t];
    __syncwarp();
    float lower;
    if constexpr(Early){
        const float cut=fast::softmax_bound(prob);
        lower=ranks.filter(prob,cut);
    }else{
        fast::softmax_warp_inplace<8,false>(prob,256,t);
        lower=ranks.compact(prob);
    }
    ranks.ordered_warp(lower);
    const float weight=ranks.weight(clamp,bias,scale);
    if(t<8){
        int id=ranks.chosen[t];
        reinterpret_cast<Rank*>(row)[t]=Rank{id,weight,map[id]};
    }
    __syncwarp();
    if(t<words){
        const uint4 v=row[t];
        reinterpret_cast<uint4*>(out)[t]=v;
        host[t]=v;
    }
}
}}
