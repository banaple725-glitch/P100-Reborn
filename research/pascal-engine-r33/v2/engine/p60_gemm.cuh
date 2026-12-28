#pragma once
#include "p60_runtime.cuh"
#include <cublas_v2.h>

namespace p60 { namespace dense {
// Bind once to an owner lane before capture. The scalar coefficients are
// copied into the CUDA graph, all tensor operands remain in device memory.
class Fp32Projection {
    cublasHandle_t handle=nullptr;
    int device;
    cudaStream_t stream;
    bool scalar;
    int scalar_width;
    Storage panel,reduced;
    static void verify(cublasStatus_t status){
        if(status!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error(
            std::string("FP32 projection: ")+cublasGetStatusString(status));
    }
public:
    explicit Fp32Projection(const Lane &lane,bool include_scalar,int columns,int width=1)
        :device(lane.device),stream(lane.stream),scalar(include_scalar),scalar_width(width){
        lane.select();
        if(width>1){
            require(scalar && columns>0,"invalid scalar projection extent");
            panel.reserve(device,size_t(columns)*width*sizeof(float));
            reduced.reserve(device,size_t(width)*sizeof(float));
            check(cudaMemsetAsync(panel.p,0,panel.bytes,stream));
            check(cudaStreamSynchronize(stream));
        }
        verify(cublasCreate(&handle));
        try{
            verify(cublasSetStream(handle,stream));
            verify(cublasSetPointerMode(handle,CUBLAS_POINTER_MODE_HOST));
        }catch(...){cublasDestroy(handle);throw;}
    }
    Fp32Projection(const Fp32Projection &)=delete;
    ~Fp32Projection(){cudaSetDevice(device);cublasDestroy(handle);}
    bool accepts(const Key &key)const{
        return key.op==Op::Logits || (scalar && key.op==Op::Gemv && key.rows==1);
    }
    void project(const Key &key,cudaStream_t s,const float *w,const float *x,float *y){
        require(s==stream && key.tokens==1 && key.weights==Scalar::F32 &&
                key.input==Scalar::F32 && key.output==Scalar::F32 &&
                key.layout==Layout::Row && key.ld>=key.columns,"incompatible FP32 GEMM binding");
        const float alpha=1,beta=0;
        // For a batched scalar-dot reduction, keep the original tile
        // width. Only the first column is live, the rest are zero padding.
        // No extra token or position passes through the decoder.
        if(key.rows==1 && scalar_width>1){
            const size_t n=sizeof(float)*key.columns;
            require(n*scalar_width==panel.bytes,"inconsistent scalar projection");
            check(cudaMemcpyAsync(panel.p,x,n,cudaMemcpyDeviceToDevice,s));
            verify(cublasSgemm(handle,CUBLAS_OP_T,CUBLAS_OP_N,1,scalar_width,key.columns,
                    &alpha,w,key.ld,panel.get<float>(),key.columns,&beta,reduced.get<float>(),1));
            check(cudaMemcpyAsync(y,reduced.p,sizeof(float),cudaMemcpyDeviceToDevice,s));
            return;
        }
        verify(cublasSgemm(handle,CUBLAS_OP_T,CUBLAS_OP_N,key.rows,1,key.columns,
                          &alpha,w,key.ld,x,key.columns,&beta,y,key.rows));
    }
};
}}

