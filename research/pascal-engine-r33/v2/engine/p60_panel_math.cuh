#pragma once
#include "p60_runtime.cuh"
#include <cublas_v2.h>

namespace p60 {namespace panel {
// Batched input projections have a different reduction tree from decode.
// Precision (FP16 accumulation or FP32) is selected by the operator ABI,
// never by a speed heuristic. Matrices are row-major [out,in].
static __global__ void round_fp16(const float *x,half *y,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)y[i]=__float2half_rn(x[i]);
}
static __global__ void widen_fp16(const half *x,float *y,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)y[i]=__half2float(x[i]);
}
class Product {
    cublasHandle_t blas=nullptr;
    Storage entry,exit;
    static void success(cublasStatus_t code){
        if(code!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error("panel matrix operation "+std::to_string(int(code)));
    }
public:
    const Lane &lane;
    explicit Product(const Lane &l,int cols,int max_in,int max_out):lane(l){
        require(cols>0 && max_in>0 && max_out>0,"panel product dimensions");
        l.select();
        entry.reserve(l.device,2ull*cols*max_in);
        exit.reserve(l.device,2ull*cols*max_out);
        success(cublasCreate(&blas));
        success(cublasSetStream(blas,l.stream));
        success(cublasSetMathMode(blas,CUBLAS_TENSOR_OP_MATH));
    }
    ~Product(){if(blas){cudaSetDevice(lane.device);cublasDestroy(blas);}}
    const half *pack(const float *x,int n){
        require(n>0 && size_t(n)*2<=entry.bytes,"panel input extent");
        round_fp16<<<(n+255)/256,256,0,lane.stream>>>(x,entry.get<half>(),n);
        return entry.get<half>();
    }
    void batched(const half *w,const half *x,float *y,int m,int n,int k,int count){
        require(m>0 && n>0 && k>0 && count>0 && size_t(m)*n*count*2<=exit.bytes,"batched panel output extent");
        const half one=1.f,zero=0.f;
        half *out=exit.get<half>();
        success(cublasGemmStridedBatchedEx(blas,CUBLAS_OP_T,CUBLAS_OP_N,m,n,k,
                &one,w,CUDA_R_16F,k,1LL*m*k,x,CUDA_R_16F,k,1LL*n*k,&zero,out,CUDA_R_16F,m,1LL*m*n,count,
                CUBLAS_COMPUTE_16F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        widen_fp16<<<(m*n*count+255)/256,256,0,lane.stream>>>(out,y,m*n*count);
    }
    void project(const half *w,const half *x,float *y,int m,int n,int k){
        require(m>0 && n>0 && k>0 && size_t(m)*n*2<=exit.bytes,"panel output extent");
        const half one=1.f,zero=0.f;
        half *out=exit.get<half>();
        success(cublasGemmEx(blas,CUBLAS_OP_T,CUBLAS_OP_N,m,n,k,&one,w,CUDA_R_16F,k,x,CUDA_R_16F,k,
                           &zero,out,CUDA_R_16F,m,CUBLAS_COMPUTE_16F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        widen_fp16<<<(m*n+255)/256,256,0,lane.stream>>>(out,y,m*n);
    }
    void project(const half *w,const float *x,float *y,int m,int n,int k){
        project(w,pack(x,k*n),y,m,n,k);
    }
    void project(const float *w,const float *x,float *y,int m,int n,int k){
        const float one=1.f,zero=0.f;
        success(cublasSgemm(blas,CUBLAS_OP_T,CUBLAS_OP_N,m,n,k,&one,w,k,x,k,&zero,y,m));
    }
};
}} // namespace p60::panel

