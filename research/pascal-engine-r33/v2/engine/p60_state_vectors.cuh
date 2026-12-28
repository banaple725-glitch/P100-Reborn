#pragma once
#include <cuda_runtime.h>
#include <cstring>
// One column contains 128 FP32 values. A four-lane group owns a column.
// Both layouts keep FP32 and identical per-lane recurrence order. The
// second layout places two consecutive updates by the same lane together.
namespace p60 { namespace fast {
template<int Columns,bool Pair> struct StateVectors {
    static constexpr int span=Pair?2:1;
    static_assert(Columns>0 && 128%Columns==0);
    __host__ __device__ static constexpr int index(int col,int step,int lane){
        return ((col/Columns)*(16/span)*Columns+(step/span)*Columns+col%Columns)*4+lane;
    }
    __host__ __device__ static constexpr int word(int col,int step,int lane){
        return index(col,step,lane)*span+step%span;
    }
    template<bool Import>static void reorder(char *bytes,size_t size){
        constexpr int block=Columns*128*sizeof(float);
        char tile[block];
        for(size_t offset=0;offset<size;offset+=block){
            for(int col=0;col<Columns;++col)for(int step=0;step<16;++step)for(int lane=0;lane<4;++lane){
                const int a=(col*64+step*4+lane)*8,b=word(col,step,lane)*8;
                std::memcpy(tile+(Import?b:a),bytes+offset+(Import?a:b),8);
            }
            std::memcpy(bytes+offset,tile,block);
        }
    }
    __device__ static __forceinline__ void load(const float *state,int col,int lane,float2 *values){
        const int first=index(col,0,lane);
        #pragma unroll
        for(int j=0;j<16/span;++j){
            const int slot=first+j*4*Columns;
            if constexpr(Pair){
                float4 v=__ldcs(reinterpret_cast<const float4*>(state)+slot);
                values[2*j]=make_float2(v.x,v.y);values[2*j+1]=make_float2(v.z,v.w);
            }else values[j]=__ldcs(reinterpret_cast<const float2*>(state)+slot);
        }
    }
    __device__ static __forceinline__ void store(float *state,int col,int lane,int step,const float2 *values){
        const int slot=index(col,step,lane);
        if constexpr(Pair){
            if(step&1){
                const float2 a=values[step-1], b=values[step];
                __stcs(reinterpret_cast<float4*>(state)+slot,make_float4(a.x,a.y,b.x,b.y));
            }
        }else __stcs(reinterpret_cast<float2*>(state)+slot,values[step]);
    }
};
}}
