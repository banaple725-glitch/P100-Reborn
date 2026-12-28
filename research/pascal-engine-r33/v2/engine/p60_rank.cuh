#pragma once
// SM60, FP16 matrices. The reduction order and operand conversions form the kernel ABI.
#include "p60_trees.cuh"
namespace p60 { namespace fast {
struct RoutePage {
    const float *l; float *w; int *i;
    float c,s,b;
    const float4 *x=nullptr; float4 *dst=nullptr;
    int *slots=nullptr;
};
template <int experts_per_thread, bool use_limit>
static __device__ void softmax_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
    float max_val = -INFINITY;

    constexpr int warp_size = 32;

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            max_val = max(max_val, vals[i]);
        }
    }

    max_val = max_xor<warp_size>(max_val);

    float sum = 0.f;

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            const float val = expf(vals[i] - max_val);
            vals[i]         = val;
            sum += val;
        } else {
            vals[i] = 0.f;
        }
    }

    sum = sum_xor<warp_size>(sum);

    const float inv_sum = 1.0f / sum;

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            vals[i] *= inv_sum;
        }
    }
}
// All eight IDs come from this token's original FP32 router. Store the
// local ID and original rank together in 16 bits. Empty entries are -1.
template<int K,int Capacity=4>
static __device__ __forceinline__ void assign_slots(int expert,int *owner,int *split) {
    static_assert(K==8 && Capacity==4);
    const int lane=threadIdx.x&31;
    const unsigned all=(1u<<K)-1;
    const unsigned a=__ballot_sync(0xffffffff,lane<K && expert<86);
    const unsigned c=__ballot_sync(0xffffffff,lane<K && expert>=171);
    const unsigned b=all^a^c;
    const int na=__popc(a),nb=__popc(b),nc=__popc(c);
    const unsigned mine=expert<86?a:expert<171?b:c;
    const int cap=min(na,min(nb,nc))>=2?2:(__popc(mine)>=7?4:3);
    const unsigned mask=__ballot_sync(0xffffffff,lane<K && __popc(mine&((1u<<lane)-1))<cap);
    const int part=lane/Capacity;
    unsigned bits=part==0?(a&mask):part==1?(b&mask):part==2?(c&mask):all^mask;
    #pragma unroll
    for(int j=0;j<Capacity-1;j++)if((lane&(Capacity-1))>j)bits&=bits-1;
    const int rank=__ffs(bits)-1;
    const int id=__shfl_sync(0xffffffff,expert,rank&31);
    const int local=id-(part==0?0:part==1?86:171);
    const unsigned desc=bits?((rank<<8)|local):0xffffu;
    const unsigned other=__shfl_xor_sync(0xffffffff,desc,1);
    if(lane<12 && !(lane&1))split[lane/2]=int(desc|(other<<16));
    if(lane>=12 && lane<16)owner[lane-12]=bits?(rank<<16)|id:-1;
    if(lane==16)owner[4]=mask;
}
// Transpose only after the full reference softmax. Now the smallest lane
// containing the maximum owns the first expert in an exact tie. All local
// indices are compile-time constants to keep the eight values in registers.
template<int Items, int K, int Hidden, int Remote, class Request>
__device__ __forceinline__ void contiguous_row(Request t) {
    static_assert(Items<=32 && K<=32 && Remote<=K && Hidden%4==0);
    if(threadIdx.x>=32) {
        if(t.dst)
            for (int i=threadIdx.x-32;i<Hidden/4;i+=blockDim.x-32)t.dst[i]=t.x[i];
        return;
    }
    __shared__ float sorted_rows[32][Items+1];
    const int lane=threadIdx.x;
    float prob[Items];
    #pragma unroll
    for(int i=0;i<Items;i++)prob[i]=t.l[32*i+lane];
    __syncwarp();
    softmax_warp_inplace<Items,false>(prob,Items*32,lane);
    #pragma unroll
    for(int i=0;i<Items;i++){
        const int id=i*32+lane;
        sorted_rows[id/Items][id%Items]=__isnanf(prob[i])?-FLT_MAX:prob[i];
    }
    __syncwarp();
    #pragma unroll
    for(int i=0;i<Items;i++)prob[i]=sorted_rows[lane][i];
    float subtotal=0.f,mine=0.f;
    int my_id=0;
    #pragma unroll 1
    for(int k=0;k<K;k++){
        float peak=prob[0];
        #pragma unroll
        for(int i=1;i<Items;i++)peak=fmaxf(peak,prob[i]);
        unsigned ties=0;
        #pragma unroll
        for(int i=0;i<Items;i++)ties|=unsigned(peak==prob[i])<<i;
        int slot=__ffs(ties)-1;
        float winner=peak;
        #pragma unroll
        for(int delta=16;delta;delta/=2)
            winner=fmaxf(winner,__shfl_xor_sync(0xffffffff,winner,delta));
        const unsigned mask=__ballot_sync(0xffffffff,peak==winner);
        const int chosen=__ffs(mask)-1;
        const int id=chosen*Items+__shfl_sync(0xffffffff,slot,chosen);
        // Accumulate in the *original* owning lane. The original reference
        // never merges the front and back halves as two rounded subtotals.
        if((id&31)==lane)subtotal+=winner;
        if(lane==k){mine=winner;my_id=id;}
        #pragma unroll
        for(int i=0;i<Items;i++)if(chosen==lane && i==slot)prob[i]=-INFINITY;
    }
    float total=sum_xor<32>(subtotal);
    const float inv=1.f/(max(total,t.c)+t.b);
    if(t.slots && t.dst)
        assign_slots<K>(my_id,t.slots,reinterpret_cast<int *>(t.dst)+Hidden+2*Remote);
    if(lane<K) {
        const float w=(mine*inv)*t.s;
        t.w[lane]=w; t.i[lane]=my_id;
        if(t.dst && lane<Remote){
            reinterpret_cast<int*>(t.dst)[Hidden+lane]=my_id;
            reinterpret_cast<float*>(t.dst)[Hidden+Remote+lane]=w;
        }
    }
}
template<int Items,int K,int Hidden,int Remote,class Request>
__global__ void contiguous_route(Request t){
    contiguous_row<Items,K,Hidden,Remote>(t);
}
}} // namespace p60::fast
