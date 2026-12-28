// SPDX-License-Identifier: MIT
#include <cuda_runtime.h>
#include <math_constants.h>
// Natural-log LSE [head,slice], normalized v [head,slice,dim]; -inf denotes empty.
// Inputs finite except empty sentinels. Outputs FP32, no aliasing.
__global__ void merge_lse(const float *lse,const float *v,float *out,float *out_lse,int slices,int dim){
    __shared__ float weights[256];
    const int h=blockIdx.x;
    if(threadIdx.x==0){
        const float *s=lse+static_cast<size_t>(h)*slices;
        float m=-CUDART_INF_F;
        for(int i=0;i<slices;++i)m=fmaxf(m,s[i]);
        float z=0;
        for(int i=0;i<slices;++i){weights[i]=isfinite(s[i])?expf(s[i]-m):0.0f;z+=weights[i];}
        if(z>0)for(int i=0;i<slices;++i)weights[i]/=z;
        out_lse[h]=z>0?m+logf(z):-CUDART_INF_F;
    }
    __syncthreads();
    for(int d=threadIdx.x;d<dim;d+=blockDim.x){
        float a=0;
        for(int i=0;i<slices;++i)if(weights[i]!=0) a=fmaf(weights[i],v[(static_cast<size_t>(h)*slices+i)*dim+d],a);
        out[static_cast<size_t>(h)*dim+d]=a;
    }
}
extern "C" cudaError_t launch_merge_lse(const float*l,const float*v,float*o,float*ol,int heads,int slices,int dim,cudaStream_t s){
    if(!l||!v||!o||!ol||heads<1||slices<1||slices>256||dim<1) return cudaErrorInvalidValue;
    merge_lse<<<heads,128,0,s>>>(l,v,o,ol,slices,dim);
    return cudaGetLastError();
}
