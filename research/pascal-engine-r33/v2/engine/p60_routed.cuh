#pragma once
#include "p60_kernels.cuh"
#include "p60_rank.cuh"
#include "p60_live_ranks.cuh"
#include "p60_expert_tiles.cuh"
#include "p60_bank_tiles.cuh"
#include "p60_reply_pair.cuh"
namespace p60 {namespace bank {
// The exact normalized softmax writes the generic descriptor on the device.
// The compiler removes the compact GGML packet output in this specialization.
struct WriteIds {
    Rank *out;
    const Slot *indices;
    struct Cell {
        Rank *where;
        const Slot *location;
        __device__ void operator=(int id){where->id=id;where->slot=location[id];}
    };
    __device__ Cell operator[](int r)const{return {out+r,indices};}
};
struct WriteWeights {
    Rank *out;
    __device__ float& operator[](int r)const{return out[r].weight;}
};
struct OrderedRequest {
    const float *l;
    WriteWeights w;
    WriteIds i;
    float c,s,b;
    static constexpr const float4 *x=nullptr;
    static constexpr float4 *dst=nullptr;
    static constexpr int *slots=nullptr;
};
template<bool OneWarp> static __global__ void ranked_tile(OrderedRequest request){
    __shared__ fast::LiveRanks set;
    const int i=threadIdx.x;
    if(i<32){
        float p[8];
        #pragma unroll
        for(int j=0;j<8;++j)p[j]=request.l[32*j+i];
        __syncwarp();
        fast::softmax_warp_inplace<8,false>(p,256,i);
        const float lower=set.compact(p);
        if constexpr(OneWarp)set.ordered_warp(lower);
    }
    if constexpr(!OneWarp)set.order();
    if(i<32){
        float factor=set.weight(request.c,request.b,request.s);
        if(i<8){request.i[i]=set.chosen[i];request.w[i]=factor;}
    }
}
static __global__ void ordered_routes(const float *logits,Rank *out,const Slot *map,float c,float s,float b){
    Rank *r=out+blockIdx.x*8;
    OrderedRequest page={logits+blockIdx.x*256,{r},{r,map},c,s,b};
    fast::contiguous_row<8,8,2048,4>(page);
}
inline void run_route(const float *logits,Rank *out,const Slot *map,const RouteSpec &spec,cudaStream_t stream){
    OrderedRequest page={logits,{out},{out,map},spec.clamp,spec.scale,spec.denominator_bias};
    fast::contiguous_route<8,8,2048,4><<<1,32,0,stream>>>(page);
}
template<unsigned H,unsigned I>
static __global__ void gated_rows(const half *weights,const float2 *x,const Rank *selected,int device,
                                   half *values,Act op,float clamp) {
    constexpr unsigned rows=4;
    static_assert(H%64==0 && I%rows==0);
    const int r=blockIdx.y;
    const Slot slot=selected[r].slot;
    if(slot.device!=device)return;
    const half *gate=weights+slot.byte_offset/sizeof(half);
    const half *up=gate+size_t(H)*I;
    fast::gate_row_warp<H,I>(reinterpret_cast<const unsigned *>(up),reinterpret_cast<const unsigned *>(gate),
                    x,values+r*I,0,blockIdx.x*rows+threadIdx.x/32,op,clamp);
}
// Each pair of FP16 values follows exactly its own original chain. No local
// pre-sum across ranks is permitted, even when they are on the same card.
template<int H,int I,int K>
static __global__ void slot_rows(const half *weights,const half *input,const Rank *selected,int device,float *rows){
    static_assert(I%64==0 && H%16==0);
    const unsigned t=threadIdx.x,r=blockIdx.x%K,lane=t%8,tile=blockIdx.x/K;
    const Slot slot=selected[r].slot;
    if(slot.device!=device)return;
    auto *down=weights+slot.byte_offset/2+size_t(2)*H*I;
    const auto *w=reinterpret_cast<const uint4 *>(down)+(tile*16+t/8)*(I/8);
    const auto *x=reinterpret_cast<const uint4 *>(input)+r*(I/8);
    unsigned chain[4]{};
    #pragma unroll 4
    for(unsigned j=lane;j<I/8;j+=8){
        const uint4 a=w[j],b=__ldg(x+j);
        const unsigned left[4]={a.x,a.y,a.z,a.w},right[4]={b.x,b.y,b.z,b.w};
        #pragma unroll
        for(int v=0;v<4;++v)
            asm("fma.rn.f16x2 %0, %1, %2, %0;" : "+r"(chain[v]) : "r"(left[v]),"r"(right[v]));
    }
    float sum[4];
    #pragma unroll
    for(int v=0;v<4;++v){
        half2 value=fast::unpack_pair(chain[v]);
        sum[v]=fast::sum_xor<8>(__low2float(value)+__high2float(value));
    }
    __shared__ float result[16];
    if(!lane)result[t/8]=(sum[0]+sum[2])+(sum[1]+sum[3]);
    __syncthreads();
    if(t<16)rows[r*H+tile*16+t]=result[t];
}
template<int K>
static __global__ void reduce_slots(const kernels::Reply *reply,int parts,const Rank *path,
                                    int h,const float *shared,const float *gate,float *out){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=h)return;
    float z=0;
    #pragma unroll
    for(int r=0;r<K;r++){
        const int device=path[r].slot.device;
        for(int b=0;b<parts;++b)if(reply[b].device==device){
            float a=reply[b].rows[r*h+i];
            z=r?__fmaf_rn(a,path[r].weight,z):__fmul_rn(a,path[r].weight);
            break;
        }
    }
    if(shared){
        const float u=gate?1.f/(1.f+expf(-gate[0])):1.f;
        z=__fadd_rn(z,__fmul_rn(u,shared[i]));
    }
    out[i]=z;
}

// Assign one or two workers per output tile, regardless of the number
// of this device's selected experts. Equal-sized rows retain their IDs.
// A warp sees the same immutable route as every other warp in this CTA.
template<int Split,int H,int I,int K,int Cache=0>
static __global__ void active_gates(const half *weights,const float2 *x,const Rank *selected,
                                   int device,half *values,Act op){
    const unsigned row=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    unsigned mask=kernels::rank_mask(selected,device,K);
    if constexpr(Split==2)if(blockIdx.y)mask&=mask-1;
    while(mask){
        const int r=__ffs(mask)-1;
        const half *gate=weights+selected[r].slot.byte_offset/sizeof(half);
        const half *up=gate+size_t(H)*I;
        fast::gate_row_warp<H,I,Cache>(reinterpret_cast<const unsigned *>(up),
            reinterpret_cast<const unsigned *>(gate),x,values+r*I,0,row,op,0.f);
        mask&=mask-1;
        if constexpr(Split==2)mask&=mask-1;
    }
}
template<int Hidden,int Width,int K>
static __global__ void active_reply_pair(const half *weights,const half *input,const Rank *rank,int device,float *rows){
    __shared__ float2 tile[16];
    const int first=blockIdx.x*(blockDim.x/4);
    unsigned bits=kernels::rank_mask(rank,device,K);
    if(blockIdx.y)bits&=bits-1;
    while(bits){
        const int r=__ffs(bits)-1;
        const half *w=weights+rank[r].slot.byte_offset/2+(2*Hidden+first)*Width;
        write_pair<Width>(reinterpret_cast<const uint4*>(w),reinterpret_cast<const uint4*>(input+r*Width),
                          rows+r*Hidden+first,tile);
        bits&=bits-1;bits&=bits-1;
        if(bits)__syncthreads();
    }
}
template<int Split,int H,int I,int K>
static __global__ void active_rows(const half *weights,const half *input,const Rank *selected,
                                   int device,float *rows){
    const unsigned t=threadIdx.x,lane=t%8,tile=blockIdx.x*(blockDim.x/8);
    __shared__ float result[32];
    unsigned mask=kernels::rank_mask(selected,device,K);
    if constexpr(Split==2)if(blockIdx.y)mask&=mask-1;
    while(mask){
        const int r=__ffs(mask)-1;
        const Slot slot=selected[r].slot;
        auto *down=weights+slot.byte_offset/2+size_t(2)*H*I;
        const auto *w=reinterpret_cast<const uint4 *>(down)+(tile+t/8)*(I/8);
        const auto *x=reinterpret_cast<const uint4 *>(input)+r*(I/8);
        const float v=down_row<I>(w,x,lane);
        if(!lane)result[t/8]=v;
        __syncthreads();
        if(t<blockDim.x/8)rows[r*H+tile+t]=result[t];
        mask&=mask-1;
        if constexpr(Split==2)mask&=mask-1;
        if(mask)__syncthreads(); // protect the first warp's stores before reusing the row
    }
}
}} // namespace p60::bank

