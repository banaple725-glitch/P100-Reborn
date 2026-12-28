#pragma once
#include <cuda/atomic>

namespace p60 { namespace cooperative {
// For cooperative grids with a producer subset. Every thread in each
// producer block calls this function. The count has its own aligned word,
// initialized once on the origin stream. Do not reuse it until the full
// grid barrier following the last producer read.
template<unsigned Blocks>
static __device__ __forceinline__ void join_producers(unsigned *count){
    __syncthreads();
    if(!threadIdx.x){
        cuda::atomic_ref<unsigned,cuda::thread_scope_device> state(*count);
        const unsigned before=state.fetch_add(1,cuda::memory_order_acq_rel);
        if(before+1!=Blocks){
            while(state.load(cuda::memory_order_relaxed)!=Blocks){}
            cuda::atomic_thread_fence(cuda::memory_order_acquire,cuda::thread_scope_device);
        }
    }
    __syncthreads();
}
static __device__ __forceinline__ void recycle_after_grid(unsigned *count){
    if(!blockIdx.x && !threadIdx.x){
        cuda::atomic_ref<unsigned,cuda::thread_scope_device> state(*count);
        state.store(0,cuda::memory_order_relaxed);
    }
}
}} // p60::cooperative
