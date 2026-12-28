#pragma once
#include <cuda_runtime.h>
namespace p60 {namespace fast {
// Each extra 64-thread block addresses a contiguous span of four
// 32-byte sectors per lane in the immutable next matrix. No store,
// synchronization, predicted ID, or access to mutable state is needed.
template<unsigned Start,unsigned Blocks>
static __device__ __forceinline__ bool stage_readout(const uint4 *columns){
    if(blockIdx.x<Start)return false;
    static_assert(Blocks*64u*4u*32u<=4u*1024*1024);
    const unsigned t=(blockIdx.x-Start)*64u+threadIdx.x;
    #pragma unroll
    for(unsigned j=0;j<4;++j){
        const auto *ptr=columns+2*(t+j*Blocks*64);
        asm volatile("prefetch.global.L2 [%0];" :: "l"(ptr));
    }
    return true;
}
}} // namespace p60::fast
