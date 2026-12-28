#pragma once
#include "p60_kernels.cuh"
#include "p60_plan.hpp"
namespace p60 { namespace norms {
// A projection (possibly multiple FP32 partials), a skip and optional bias
// produce a live residual AND a normalized input. Neither can be discarded.
// Separate packets never cross a publish or a cursor update at this level.
struct Pair {
    Key shape;
    Choice code;
    static Pair compile(const Registry &db,Key shape,bool allow=true){
        shape.op=Op::ResidualNorm;shape.weights=Scalar::F32;
        return {shape,allow?db.bind(shape):Choice{}};
    }
    explicit operator bool()const{return code.impl!=Kernel::Unsupported;}
    // The tensor ordering is part of the graph. In particular an owned
    // residual can be updated in place, but a pinned view is only readable.
    void add(Program &p,int segment,std::vector<int> reads,std::vector<int> writes)const{
        require(bool(*this),"unavailable normalization pair");
        p.add(segment,shape,code,std::move(reads),std::move(writes));
    }
};
struct Operands {
    float *residual,*dest;
    const float *branch,*skip,*scale;
    const float *replies=nullptr,*bias=nullptr;
    float *published=nullptr;
    int *index=nullptr;
    const int *cursor=nullptr;
    float epsilon=0;
    int participants=1;
};
// Each CTA reads the pinned replies as independent float4 transactions.
// Keep the order of both the device sum and the 256-lane normalization.
// Shared memory converts the vector return layout into the scalar FMA rows.
template<int Width,int Max>
static __global__ void return_rms(Operands a){
    static_assert(Width%4==0);
    __shared__ float4 row[Width/4];
    __shared__ float parts[8];
    int t=threadIdx.x;
    #pragma unroll
    for(int r=0;r<(Width+1023)/1024;++r){
        int i=t+256*r;
        if(i<Width/4){
            float4 values[Max-1];
            #pragma unroll
            for(int j=1;j<Max;++j)if(j<a.participants)
                values[j-1]=__ldcv(reinterpret_cast<const float4*>(a.replies)+(j-1)*(Width/4)+i);
            auto z=reinterpret_cast<const float4*>(a.branch)[i];
            #pragma unroll
            for(int j=1;j<Max;++j)if(j<a.participants){
                const float4 b=values[j-1];
                z.x+=b.x;z.y+=b.y;z.z+=b.z;z.w+=b.w;
            }
            if(a.bias){
                const float4 b=reinterpret_cast<const float4*>(a.bias)[i];
                z.x+=b.x;z.y+=b.y;z.z+=b.z;z.w+=b.w;
            }
            const float4 v=reinterpret_cast<const float4*>(a.skip)[i];
            z=make_float4(v.x+z.x,v.y+z.y,v.z+z.z,v.w+z.w);
            row[i]=z;reinterpret_cast<float4*>(a.residual)[i]=z;
        }
    }
    __syncthreads();
    constexpr int N=(Width+255)/256;
    float input[N],ss=0;
    #pragma unroll
    for(int r=0;r<N;++r){
        int j=t+256*r;
        if(j<Width){
            input[r]=reinterpret_cast<const float*>(row)[j];
            ss=__fmaf_rn(input[r],input[r],ss);
        }
    }
    float scale=rsqrtf(kernels::block_value<false>(ss,parts)/Width+a.epsilon);
    #pragma unroll
    for(int r=0;r<N;++r){
        int j=t+256*r;
        if(j<Width){
            const float z=(input[r]*scale)*a.scale[j];
            a.dest[j]=z;
            if(a.published)a.published[j]=z;
        }
    }
    if(!t && a.index){
        *a.index=*a.cursor;
        if(a.published)reinterpret_cast<int*>(a.published)[Width]=*a.cursor;
    }
}
inline void launch(const Key &k,const Choice &c,const Operands &a,cudaStream_t st){
    if(c.impl==Kernel::ReturnRms){
        require(k.shards==a.participants,"bound return count");
        relay::ReturnShape::columns(k.columns,[&](auto width){
            relay::ReturnShape::sources(a.participants,[&](auto n){
                return_rms<decltype(width)::value,decltype(n)::value><<<1,256,0,st>>>(a);
            });
        });
        return;
    }
    require(c.impl==Kernel::AddRms,"residual layout needs a separate consumer");
    auto run=[&](auto width){
        kernels::add_rms<decltype(width)::value><<<1,256,0,st>>>(
            a.branch,a.skip,a.scale,a.residual,a.dest,a.epsilon);
    };
    if(k.columns==2048)run(std::integral_constant<int,2048>{});
    else if(k.columns==4096)run(std::integral_constant<int,4096>{});
    else run(std::integral_constant<int,1024>{});
}
}} // namespace p60::norms
