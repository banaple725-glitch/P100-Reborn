#pragma once
#include <cfloat>
#include "p60_pair_rank.cuh"
namespace p60 {namespace fast {
// For an exact 256:8 router, the worst of eight disjoint maxima is
// never larger than the eighth best probability. Take the tighter of
// two such partitions. Equal probabilities stay in ascending ID order.
struct LiveRanks {
    int ids[256],chosen[8],live;
    float values[256],bests[8];
    __device__ __forceinline__ float compact(float (&p)[8]){
        float a=-FLT_MAX;
        #pragma unroll
        for(int i=0;i<8;++i){
            if(__isnanf(p[i]))p[i]=-FLT_MAX;
            a=fmaxf(a,p[i]);
        }
        float b=a;
        #pragma unroll
        for(int i=1;i<=2;i<<=1){
            a=fmaxf(a,__shfl_xor_sync(0xffffffffu,a,i));
            b=fmaxf(b,__shfl_xor_sync(0xffffffffu,b,8*i));
        }
        #pragma unroll
        for(int i=1;i<=4;i<<=1){
            a=fminf(a,__shfl_xor_sync(0xffffffffu,a,4*i));
            b=fminf(b,__shfl_xor_sync(0xffffffffu,b,i));
        }
        return filter(p,fmaxf(a,b));
    }
    __device__ __forceinline__ float filter(float (&p)[8],float threshold){
        const int lane=threadIdx.x&31;
        int base=0;
        #pragma unroll
        for(int i=0;i<8;++i){
            unsigned mask=__ballot_sync(0xffffffffu,p[i]>=threshold);
            if(p[i]>=threshold){
                int at=base+__popc(mask&((1u<<lane)-1));
                ids[at]=32*i+lane;values[at]=p[i];
            }
            base+=__popc(mask);
        }
        if(!lane)live=base;
        return threshold;
    }
    __device__ __forceinline__ void ordered_warp(float lower){
        const unsigned l=threadIdx.x;
        __syncwarp();
        const float v=l<unsigned(live)?values[l]:lower;
        const unsigned delta=__float_as_uint(v)-__float_as_uint(lower);
        const bool keyed=__all_sync(0xffffffffu, __float_as_uint(lower)<0x7f800000u &&
                __float_as_uint(v)<0x7f800000u && delta<0x8000000u);
        if(live<=32 && keyed){
            place_key<8>(l,live,delta,ids,values,chosen,bests);
        }else{
            // Ascending ordinal breaks ties even if every expert ties.
            for(int index=l;index<live;index+=32){
                float x=values[index];
                int rank=0;
                #pragma unroll 4
                for(int j=0;j<live;++j)rank+=j<index?values[j]>=x:values[j]>x;
                if(rank<8){chosen[rank]=ids[index];bests[rank]=x;}
            }
        }
        __syncwarp();
    }
    // Four warps independently count how many earlier (or strictly
    // better) elements precede each of eight candidates per warp.
    // No range restriction or loss of mantissa bits on the narrow path.
    __device__ __forceinline__ void order(){
        __syncthreads();
        const int t=threadIdx.x,l=t&31;
        if(live<=32){
            if(t<128){
                float v=l<live?values[l]:-FLT_MAX;
                #pragma unroll
                for(int j=0;j<8;++j){
                    const int at=(t>>5)*8+j;
                    float peer=__shfl_sync(0xffffffffu,v,at);
                    int rank=__popc(__ballot_sync(0xffffffffu,v>peer || (v==peer && l<at)));
                    if(l==at && at<live && rank<8){
                        chosen[rank]=ids[l];bests[rank]=v;
                    }
                }
            }
        }else{
            for(int i=t;i<live;i+=blockDim.x){
                int rank=0;
                float v=values[i];
                #pragma unroll 4
                for(int j=0;j<live;++j)
                    rank+=j<i?values[j]>=v:values[j]>v;
                if(rank<8){chosen[rank]=ids[i];bests[rank]=v;}
            }
        }
        __syncthreads();
    }
    __device__ __forceinline__ float weight(float clamp,float bias,float scale)const{
        const int l=threadIdx.x&31;
        float sum=0.f;
        #pragma unroll
        for(int r=0;r<8;++r)if((chosen[r]&31)==l)sum+=bests[r];
        #pragma unroll
        for(int d=16;d;d>>=1)sum+=__shfl_xor_sync(0xffffffffu,sum,d);
        return (bests[l&7]*(1.f/(fmaxf(sum,clamp)+bias)))*scale;
    }
};
}} // namespace p60::fast

