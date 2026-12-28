#pragma once
#include "p60_trees.cuh"
namespace p60 {namespace fast {
// After the token's four queries become visible, hold one float4 per
// head in every lane. Two rounds keep the registers live for a second
// group of four *different* representatives. No state survives a token.
struct StripeIndex {
    float4 held[4];
    __device__ __forceinline__ void load(const float4 *query){
        const unsigned lane=threadIdx.x&31,local=(lane>>1)&3;
        #pragma unroll
        for(unsigned j=0;j<4;j++)held[j]=__ldg(query+32*(local^j)+lane);
    }
    __device__ __forceinline__ float score(const float4 (&keys)[4],const float *weights){
        float heads[4];
        #pragma unroll
        for(unsigned j=0;j<4;j++){
            const float4 q=held[j];
            float sum[4]={};
            #pragma unroll
            for(unsigned i=0;i<4;i++){
                mad(sum[i],q.x,keys[i].x);
                mad(sum[i],q.y,keys[i].y);
                mad(sum[i],q.z,keys[i].z);
                mad(sum[i],q.w,keys[i].w);
            }
            const float x=__fadd_rn(sum[0],__shfl_xor_sync(0xffffffffu,sum[2],16));
            const float y=__fadd_rn(sum[1],__shfl_xor_sync(0xffffffffu,sum[3],16));
            heads[j]=__fadd_rn(x,__shfl_xor_sync(0xffffffffu,y,8));
        }
        const float x=__fadd_rn(heads[0],__shfl_xor_sync(0xffffffffu,heads[2],4));
        const float y=__fadd_rn(heads[1],__shfl_xor_sync(0xffffffffu,heads[3],4));
        const float z=__fadd_rn(x,__shfl_xor_sync(0xffffffffu,y,2));
        const float dot=__fadd_rn(z,__shfl_xor_sync(0xffffffffu,z,1));
        float total=0.f;
        #pragma unroll
        for(int h=0;h<4;h++){
            const float ordered=__shfl_sync(0xffffffffu,dot,2*h,8);
            total+=(ordered>0.f?ordered:0.f)*weights[h];
        }
        return total;
    }
    template<bool Native,class Range>
    __device__ __forceinline__ void run(const float4 *query,const half *pool,const float *weights,
            Range mask,float *scores,Range rows,unsigned length,unsigned shift,unsigned capacity){
        load(query);
        const unsigned lane=threadIdx.x&31,warp=threadIdx.x>>5,local=lane>>3;
        const unsigned tiles=length/16;
        #pragma unroll 1
        for(unsigned pass=0;pass<2;pass++){
            const unsigned idx=2*blockIdx.x+pass;
            if(idx>=tiles)break;
            const unsigned block=idx?idx-1:tiles-1;
            const unsigned begin=(block*4+warp)*4;
            uint2 raw[4];
            #pragma unroll
            for(unsigned j=0;j<4;j++){
                const unsigned i=begin+(local^j);
                const unsigned row=i<rows.prefix?rows.first+(i<<2):rows.padding;
                const auto *p=reinterpret_cast<const uint2*>(
                         reinterpret_cast<const char*>(pool)+(size_t(row)<<shift));
                raw[j]=__ldg(p+lane);
            }
            float4 keys[4];
            #pragma unroll
            for(int j=0;j<4;j++){
                const float2 a=to_floats(raw[j].x),b=to_floats(raw[j].y);
                keys[j]=make_float4(a.x,a.y,b.x,b.y);
            }
            const unsigned col=begin+local;
            const float total=score(keys,weights);
            float result;
            if constexpr(Native){
                const unsigned bits=col<mask.prefix?mask.first:mask.padding;
                result=total+__half2float(__ushort_as_half((unsigned short)bits));
            }else result=col<mask.prefix?total:-INFINITY;
            if(!(lane&7))scores[col]=result;
            if constexpr(Native){
                if(!idx && warp==3 && length<capacity){
                    const float v=__shfl_sync(0xffffffffu,result,24);
                    auto *suffix=reinterpret_cast<float4*>(scores);
                    for(unsigned j=length/4+lane;j<capacity/4;j+=32)
                        suffix[j]=make_float4(v,v,v,v);
                }
            }
        }
    }
};
}} // p60::fast
