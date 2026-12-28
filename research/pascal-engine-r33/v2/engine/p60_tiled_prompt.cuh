#pragma once
#include "p60_sparse_attention.cuh"
#include "p60_attention_plan.cuh"
#include <cfloat>

// A batch may attend to a sparse set of rows while reducing the products
// in the original dense tile order. Record each visible row once. Never
// fetch the padding, masked groups or the future portion of a causal tile.
namespace p60 { namespace sparse {
using RowBits=unsigned long long;
static __global__ void group_prompt(RowBits *tiles,int groups,const int *rows,
                                    const half *mask,int count){
    for(int i=threadIdx.x;i<groups;i+=blockDim.x)tiles[i]=0;
    __syncthreads();
    for(int i=threadIdx.x;i<count;i+=blockDim.x){
        if(__half2float(mask[i])!=0.f)continue;
        const unsigned r=rows[i];
        atomicOr(tiles+(r>>6),1ull<<(r&63));
    }
}
static __global__ void prompt_tiles(const RowBits *tiles,int groups,const float2 *q,
        const half2 *k,const half2 *v,float *out,float2 *state){
    const unsigned head=blockIdx.x,part=blockIdx.y,t=threadIdx.x,lane=t&31;
    const unsigned shard=head*gridDim.y+part;
    const unsigned offset=(head>>3)*128;
    __shared__ half2 query[128];
    __shared__ float dot[64];
    __shared__ half2 weights[64];
    #pragma unroll
    for(int a=0;a<128;a+=64){
        const float2 x=q[head*128+a+t];
        query[a+t]=__hmul2(__floats2half2_rn(x.x*0.0625f,x.y*0.0625f),__float2half2_rn(.25f));
    }
    __syncthreads();
    half2 pair[2]={__float2half2_rn(0.f),__float2half2_rn(0.f)};
    float peak=-0.5f*FLT_MAX,sum=0.f;
    for(unsigned g=part;g<unsigned(groups);g+=gridDim.y){
        const auto active=tiles[g];
        if(!active)continue;
        auto base=(g<<6)*256+offset;
        float acc=-INFINITY;
        if((active>>t)&1ull){
            acc=0.f;
            #pragma unroll 8
            for(int d=0;d<128;++d){
                const float2 x=__half22float2(__hmul2(k[base+t*256+d],query[d]));
                acc+=x.x+x.y;
            }
            acc*=4.f;
        }
        dot[t]=acc;
        __syncthreads();
        const float a=dot[lane],b=dot[lane+32];
        float next=fmaxf(peak,fmaxf(a,b)+3.f*.6931f);
        #pragma unroll
        for(int bit=16;bit;bit>>=1)next=fmaxf(next,__shfl_xor_sync(0xffffffffu,next,bit));
        const float change=expf(peak-next);
        const float x=expf(a-next),y=expf(b-next);
        peak=next;
        sum=sum*change+(x+y);
        weights[t]=__float2half2_rn(t<32?x:y);
        const half2 scale=__float2half2_rn(change);
        __syncthreads();
        // On the SM60 multi-column path the product for physical row
        // zero is rounded before adding it to the rescaled accumulator.
        // Later rows use the opposite contraction. A masked first row
        // leaves just the rescaling, even if the next row is live.
        #pragma unroll
        for(int j=0;j<2;++j){
            if(active&1ull){
                const half2 term=__hmul2(v[base+t+64*j],weights[0]);
                pair[j]=__hfma2(pair[j],scale,term);
            }else pair[j]=__hmul2(pair[j],scale);
        }
        for(RowBits rem=active&~1ull;rem;rem&=rem-1){
            const unsigned r=__ffsll(static_cast<long long>(rem))-1;
            #pragma unroll
            for(int j=0;j<2;++j)pair[j]=__hfma2(v[base+r*256+t+64*j],weights[r],pair[j]);
        }
        __syncthreads();
    }
    #pragma unroll
    for(int j=0;j<2;++j)
        reinterpret_cast<float2*>(out)[shard*128+t+64*j]=__half22float2(pair[j]);
    sum=fast::sum_xor<32>(sum);
    if(!t)state[shard]=make_float2(peak,sum);
}
// The prompt phase retains its own partition geometry. Scratch is reused
// by all attention blocks in stream order, even for disjoint decode graphs.
struct TilePrompt {
    Storage scratch;
    int parts,groups,capacity;
    const bool sequential_index;
    TilePrompt(const Lane &l,int n,int width):groups((n+63)/64),capacity(n),sequential_index(width>=8){
        int sm=0,cc=0,minor=0;
        check(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,l.device));
        check(cudaDeviceGetAttribute(&cc,cudaDevAttrComputeCapabilityMajor,l.device));
        check(cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,l.device));
        require(cc==6 && minor==0 && width>=2,"FP16 prompt tile specialization");
        // Two resident tiles per SM. Each tile covers one KV group and
        // at most four prompt rows. Match the reduction span at bind time.
        const int per_wave=2*sm,dest=2*((width+3)/4);
        // Preserve the long input tiling decision as well. Start at the
        // resident blocks/SM, then raise KV partitions until the first
        // well-filled wave; extra waves change the FP16 accumulation.
        int best=0,chosen=0;
        parts=std::min(2,groups);
        for(int split=parts;split<=groups;++split){
            const int blocks=dest*split,waves=(blocks+per_wave-1)/per_wave;
            if(best>=95 && waves>chosen)break;
            const int utilization=int(100ll*blocks/(waves*per_wave));
            if(utilization>best){parts=split;best=utilization;chosen=waves;}
        }
        require(parts<=128 && groups>0,"tiled prompt extent");
        scratch.reserve(l.device,attention::Partitions::scratch(16,256,parts)+groups*sizeof(RowBits));
    }
    float *values()const{return scratch.get<float>();}
    float2 *stats()const{return scratch.get<float2>(size_t(16*256)*parts*sizeof(float));}
    void launch(cudaStream_t s,const int *rows,const half *mask,int count,const float2 *query,
                const half2 *k,const half2 *v,int n)const{
        require(n==capacity,"shared prompt geometry changed");
        auto *bits=scratch.get<RowBits>(attention::Partitions::scratch(16,256,parts));
        group_prompt<<<1,256,0,s>>>(bits,groups,rows,mask,count);
        prompt_tiles<<<dim3(16,parts),64,0,s>>>(bits,groups,query,k,v,values(),stats());
    }
};
}}
