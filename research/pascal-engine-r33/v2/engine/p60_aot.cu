// Standalone Pascal cubin. These entry points form a small, versioned ABI:
// FP32 row-major W[256,2048], FP32 x[2048], FP32 scores[256]. The text
// model adapter preserves its own reduction contract on an incompatible route.
#include <cuda_runtime.h>
namespace {
template<int Rows> __device__ __forceinline__ void project(const float *__restrict__ w,
                                                        const float *__restrict__ x,float *__restrict__ y){
    const int t=blockIdx.x*blockDim.x+threadIdx.x;
    const int row=(t>>5)*Rows,lane=t&31;
    if(row>=256)return;
    float z[Rows]={};
    #pragma unroll 8
    for(unsigned j=0;j<64;j++){
        const float activation=__ldg(x+lane+32*j);
        #pragma unroll
        for(int n=0;n<Rows;n++){
            const auto v=__ldcs(w+(row+n)*2048+lane+32*j);
            z[n]=__fmaf_rn(v,activation,z[n]);
        }
    }
    #pragma unroll
    for(int d=16;d;d>>=1){
        #pragma unroll
        for(int n=0;n<Rows;n++)z[n]=__fadd_rn(z[n],__shfl_down_sync(0xffffffffu,z[n],d));
    }
    if(!lane){
        #pragma unroll
        for(int n=0;n<Rows;n++)y[row+n]=z[n];
    }
}
}
extern "C" __global__ __launch_bounds__(256,4) void pascal_router_warp_v1(const float *w,const float *x,float *y){
    project<1>(w,x,y);
}
extern "C" __global__ __launch_bounds__(256,4) void pascal_router_pair_v1(const float *w,const float *x,float *y){
    project<2>(w,x,y);
}
