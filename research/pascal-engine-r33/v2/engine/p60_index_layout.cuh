#pragma once
#include "p60_trees.cuh"
#include "p60_sector_rows.cuh"
namespace p60 { namespace fast {
// Each physical row has 128 raw and 128 pooled FP16 values. Divide the
// entire allocation into two equal planes. Every group of 16 rows has
// four representatives (3, 7, 11, 15). Store those first, with each of
// their four 64-byte sectors permuted inside the group. The other 12
// pooled rows and the incomplete last group are also fully retained.
struct IndexLayout {
    unsigned cap;
    __device__ __forceinline__ unsigned pooled(unsigned row,unsigned col)const{
        const unsigned complete=(cap>>4)*4;
        if(row>=4*complete)return row;
        const unsigned i=row>>2,which=row&3;
        return which==3?sector_row(i,col):complete+3*i+which;
    }
};
// Snapshot files keep the interleaved format. Transform a bounded chunk
// in either direction without changing even the unused pooled halfwords.
template<bool Pack>
static __global__ void index_rows(const uint4 *src,uint4 *dst,IndexLayout layout,unsigned start,unsigned count){
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    const unsigned row=i>>5,col=i&15;
    if(row>=count)return;
    const unsigned absolute=row+start;
    const unsigned physical=(i&16)?layout.cap+layout.pooled(absolute,col*8):absolute;
    const unsigned offset=physical*16+col;
    if constexpr(Pack)dst[offset]=src[i];
    else dst[i]=src[offset];
}
}}