// SPDX-License-Identifier: MIT
#include <cuda_fp16.h>
#include <cuda_runtime.h>

template<bool Packed>
__global__ void gemv(const __half *w, const __half *x, float *y, int m, int n) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= m) return;
    const __half *wr = w + static_cast<size_t>(row) * n;
    float a = 0.0f, b = 0.0f;
    if (Packed) {
        auto wp = reinterpret_cast<const __half2 *>(wr);
        auto xp = reinterpret_cast<const __half2 *>(x);
        for (int i = lane; i < n / 2; i += 32) {
            float2 wv=__half22float2(wp[i]), xv=__half22float2(xp[i]);
            a = fmaf(wv.x, xv.x, a);
            b = fmaf(wv.y, xv.y, b);
        }
    } else {
        for (int i = lane; i < n; i += 32) a = fmaf(__half2float(wr[i]), __half2float(x[i]), a);
    }
    a += b;
    for (int s=16; s; s>>=1) a+=__shfl_down_sync(0xffffffffu,a,s);
    if (!lane) y[row]=a;
}
extern "C" cudaError_t launch_gemv(const __half *w,const __half *x,float*y,int m,int n,bool packed,cudaStream_t s){
    if(!w||!x||!y||m<1||n<1)return cudaErrorInvalidValue;
    const bool ok=packed && !(n&1) && !(reinterpret_cast<size_t>(w)&3) && !(reinterpret_cast<size_t>(x)&3);
    const unsigned blocks=1+(m-1)/4;
    if(ok)gemv<true><<<blocks,128,0,s>>>(w,x,y,m,n);
    else gemv<false><<<blocks,128,0,s>>>(w,x,y,m,n);
    return cudaGetLastError();
}
