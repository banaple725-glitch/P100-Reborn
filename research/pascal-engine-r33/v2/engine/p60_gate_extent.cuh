#pragma once
#include "p60_project_pairs.cuh"
namespace p60 { namespace fast {
// A gated recurrent block can postpone its Z rows until the state
// work starts. Its state tiles have no readers in the Z interval. The
// stream joins both sets of blocks before committing history and gates.
static __global__ void project_before_state(const uint4 *w,const uint4 *x,float *out){
    unsigned r=blockIdx.x*4+(threadIdx.x>>5);
    if(r>=2048)r+=1024;
    project_at<1>(w,x,out,r);
}
template<int Rows>
static __device__ __forceinline__ bool project_with_state(const uint4 *w,const uint4 *x,float *out){
    static_assert(Rows==1 || Rows==2);
    if(blockIdx.x<64)return false;
    unsigned r=2048+((blockIdx.x-64)*2+(threadIdx.x>>5))*Rows;
    project_at<Rows>(w,x,out,r);
    return true;
}
}} // p60::fast
