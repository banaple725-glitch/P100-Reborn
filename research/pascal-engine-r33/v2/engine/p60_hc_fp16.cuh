#pragma once
// Standalone natural-order HC, specialized for four 2048-channel planes.
// The 260 rows retain the original half2 chains and the original FP32 tree.
#include "p60_shared.cuh"
#include "p60_matrix_band.cuh"
namespace p60 { namespace fast {
static __device__ __forceinline__ unsigned hc_word(unsigned word){
    const unsigned p=word&3,lane=(word>>2)&7,chunk=word>>5;
    const unsigned team=2*chunk+(p&1);
    const unsigned vector=2*(p>>1)+(lane>>2);
    return (vector<<5)+(team<<2)+(lane&3);
}

}}
namespace p60 { namespace hb {
static __device__ __forceinline__ float pair(unsigned h) {
    float lo,hi;
    asm("{.reg .b16 a,b; mov.b32 {a,b},%2; cvt.f32.f16 %0,a; cvt.f32.f16 %1,b;}"
        :"=f"(lo),"=f"(hi):"r"(h));
    return lo+hi;
}
static __device__ __forceinline__ void accumulate(uint4 a,uint4 x,unsigned (&h)[4]) {
    asm("fma.rn.f16x2 %0,%1,%2,%0;":"+r"(h[0]):"r"(a.x),"r"(x.x));
    asm("fma.rn.f16x2 %0,%1,%2,%0;":"+r"(h[1]):"r"(a.y),"r"(x.y));
    asm("fma.rn.f16x2 %0,%1,%2,%0;":"+r"(h[2]):"r"(a.z),"r"(x.z));
    asm("fma.rn.f16x2 %0,%1,%2,%0;":"+r"(h[3]):"r"(a.w),"r"(x.w));
}
// Keep the compressed 128-word input in hc_word order. Reorder the four
// planes of W instead so every lane loads each activation pair just once.
static __global__ void planes_layout(const unsigned *w,uint4 *tiles) {
    const unsigned f=blockIdx.x,i=threadIdx.x;
    const auto *a=w+f*128+i;
    constexpr unsigned stride=2048*128;
    tiles[f*128+p60::fast::hc_word(i)]=make_uint4(a[0],a[stride],a[2*stride],a[3*stride]);
}
template<int Bit>
static __device__ __forceinline__ float keep(float a,float b) {
    const bool high=(threadIdx.x&Bit)!=0;
    const float other=__shfl_xor_sync(0xffffffffu,high?a:b,Bit);
    return high?other+b:a+other;
}
// Logical lane 4*t+j keeps all 16 original half2 recurrence steps. Take
// both operands directly in their contiguous layout. Each group of eight
// lanes computes one complete logical 32-lane subtotal.
template<unsigned Threads,unsigned Bytes=0>
static __global__ void linear_hc(const uint4 *__restrict__ weights,const uint4 *__restrict__ input,
                                 float *scaled,float *silu,half *broadcast){
    static_assert(Threads==32 || Threads==64);
    constexpr unsigned pieces=64/Threads;
    const unsigned t=threadIdx.x,row=blockIdx.x;
    unsigned a[pieces][4]={};
    #pragma unroll
    for(unsigned k=0;k<1024;k+=64){
        #pragma unroll
        for(unsigned j=0;j<pieces;j++){
            const unsigned col=k+t+j*Threads;
            static_assert(!Bytes || Bytes==512 || Bytes==1024);
            const unsigned at=matrix::four_row_offset<sizeof(uint4)>(row,col,Bytes);
            const uint4 w=__ldcs(weights+at);
            const uint4 x=__ldg(input+col);
            accumulate(w,x,a[j]);
        }
    }
    float partial[pieces];
    #pragma unroll
    for(unsigned j=0;j<pieces;j++){
        const auto &p=a[j];
        partial[j]=p60::fast::reduce_quads<8>(pair(p[0]),pair(p[1]),pair(p[2]),pair(p[3]));
    }
    float sum;
    if constexpr(Threads==64){
        __shared__ float warp[8];
        if(!(t&7))warp[t>>3]=partial[0];
        __syncthreads();
        if(t>=32)return;
        sum=t<8?warp[t]:0.f;
        #pragma unroll
        for(int bit=16;bit>0;bit>>=1)sum+=__shfl_xor_sync(0xffffffffu,sum,bit);
    }else{
        // Both original groups were followed by two zero-padded XOR stages.
        sum=((partial[0]+0.f)+0.f)+((partial[1]+0.f)+0.f);
        sum+=__shfl_xor_sync(0xffffffffu,sum,16);
        sum+=__shfl_xor_sync(0xffffffffu,sum,8);
    }
    if(!t){
        const float z=.25f*sum+0.f;
        scaled[row]=z;
        if(row<256){
            const float h=z/(1.f+expf(-z));
            silu[row]=h;
            broadcast[2*p60::fast::hc_word(row/2)+(row&1)]=__float2half_rn(h);
        }
    }
}

namespace vector {
static __device__ __forceinline__ half2 half_pair(unsigned v){
    return __half2_raw{static_cast<unsigned short>(v),static_cast<unsigned short>(v>>16)};
}
// Preserve the frozen sm60_hc_interleave.cuh feature code. Only its physical
// warp index is supplied by the calling grid.
// Stage one lane of each 8-lane group, then make one 32-byte
// contiguous half write to each of the unchanged input destinations.
template<bool Plane,bool Prefetch,bool EarlyProb,int W>
static __global__ void publish(const uint4 *__restrict__ tiles,const float2 *__restrict__ x,
          const float *__restrict__ norm,float *__restrict__ mixed,float *debug,
          half *resident,half *mapped){
    static_assert(W==16 || W==8);
    const int t=threadIdx.x,warp=t>>5,lane=t&31,start=blockIdx.x*16;
    __shared__ float gates[4][16];
    float cache[4];
    if constexpr(Prefetch)if(t<16){
        #pragma unroll
        for(int j=0;j<4;++j)cache[j]=__ldg(norm+j*2048+start+t);
    }
    #pragma unroll 1
    for(int r=0;r<16;r+=W){
        const unsigned feature=start+r+warp;
        const unsigned plane=Plane?lane&3:lane>>3;
        float result;
        if constexpr(!Plane){
        const uint4 *w=tiles;
    const auto *input=reinterpret_cast<const uint4 *>(x);
    uint4 weights[4];
    #pragma unroll
    for(int i=0;i<4;i++)weights[i]=__ldg(w+feature*128+i*32+lane);

    float leaves[4][4];
    #pragma unroll
    for(int v=0;v<4;v++){
        const uint4 a=weights[v],b=__ldg(input+v*8+(lane&7));
        const unsigned matrix[]={a.x,a.y,a.z,a.w},act[]={b.x,b.y,b.z,b.w};
        #pragma unroll
        for(int j=0;j<4;j++){
            half2 product=make_half2(0.f,0.f);
            product+=half_pair(matrix[j])*half_pair(act[j]);
            leaves[v][j]=__low2float(product)+__high2float(product);
        }
    }
    // Original offsets 4,2,1 are all local. Next reduce (p0+p2) and
    // (p1+p3), combine their results, then chunks 0+2 and 1+3.
    float sum[2];
    #pragma unroll
    for(int h=0;h<2;h++){
        float pair[4];
        #pragma unroll
        for(int j=0;j<4;j++)pair[j]=leaves[2*h][j]+leaves[2*h+1][j];
        sum[h]=(pair[0]+pair[2])+(pair[1]+pair[3]);
    }
    float gate=sum[0]+sum[1];
    gate=(gate+__shfl_xor_sync(0xffffffff,gate,1,8))+0.f;
    gate+=__shfl_xor_sync(0xffffffff,gate,4,8);
    gate+=__shfl_xor_sync(0xffffffff,gate,2,8);
        result=gate;
        }else{
        const auto *packet=reinterpret_cast<const unsigned *>(x);
        const unsigned f=feature;
    uint4 w[4];
    #pragma unroll
    for(int v=0;v<4;++v)w[v]=__ldg(tiles+f*128+32*v+lane);
    float halves[2];
    #pragma unroll
    for(int b=0;b<2;b++){
        float pair_sum[4];
        #pragma unroll
        for(int k=0;k<2;k++){
            const unsigned v=2*b+k;
            const unsigned x=__ldg(packet+v*32+lane);
            unsigned h[4]={};
            accumulate(w[v],make_uint4(x,x,x,x),h);
            #pragma unroll
            for(int r=0;r<4;r++){
                float term=pair(h[r]);
                if(!k)pair_sum[r]=term;
                else pair_sum[r]+=term;
            }
        }
        // For each plane, (j0+j2)+(j1+j3). The two low bits now
        // identify the selected plane rather than the original word j.
        float a=keep<2>(pair_sum[0],pair_sum[2]);
        float b1=keep<2>(pair_sum[1],pair_sum[3]);
        halves[b]=keep<1>(a,b1);
    }
    float gate=halves[0]+halves[1];
    gate=(gate+__shfl_xor_sync(0xffffffffu,gate,4))+0.f;
    gate+=__shfl_xor_sync(0xffffffffu,gate,16);
    gate+=__shfl_xor_sync(0xffffffffu,gate,8);
        result=gate;
        }
        const float y=EarlyProb?1.f/(1.f+expf(-result)):result;
        if(Plane?lane<4:!(lane&7)){
            gates[plane][r+warp]=y;
            if(debug)debug[plane*2048+feature]=result;
        }
    }
    __syncthreads();
    if(t<16){
        float out=0.f;
        #pragma unroll
        for(int j=0;j<4;++j){
            const float z=Prefetch?cache[j]:__ldg(norm+j*2048+start+t);
            const float prob=EarlyProb?gates[j][t]:1.f/(1.f+expf(-gates[j][t]));
            out+=z*prob;
        }
        const float val=.25f*out;
        mixed[start+t]=val;
        const half unit=__float2half_rn(val);
        resident[start+t]=unit;
        if(mapped)mapped[start+t]=unit;
    }
}
}}}
