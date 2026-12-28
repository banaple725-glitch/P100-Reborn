#pragma once
namespace p60 { namespace dense {
// One tile contains 16 complete FP16 rows of 2048. Only the private
// resident copy is rearranged, once after upload. Eight independent
// instructions of four consecutive CTAs then visit eight contiguous
// 8 KiB intervals. A full-CTA fence separates all reads from writes.
struct PanelStripes {
    static constexpr int rows=16,threads=512,words=4096;
    static __device__ __forceinline__ unsigned offset(unsigned block,unsigned lane,unsigned pass,unsigned side){
        return (block>>2)*words+(2*pass+side)*threads+(block&3)*128+lane;
    }
};
static __global__ void pack_stripes_2048(uint4 *weights){
    const unsigned t=threadIdx.x;
    uint4 *base=weights+blockIdx.x*PanelStripes::words;
    const unsigned first=(t>>6)*2,lane=t&63;
    uint4 slot[8];
    #pragma unroll
    for(int i=0;i<8;++i)slot[i]=base[(first+(i&1))*256+64*(i>>1)+lane];
    __syncthreads();
    #pragma unroll
    for(int i=0;i<8;++i)base[PanelStripes::threads*i+t]=slot[i];
}
}}
