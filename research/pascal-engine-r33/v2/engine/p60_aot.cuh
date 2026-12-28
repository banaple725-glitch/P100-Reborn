#pragma once
#include "p60_kernels.cuh"
#include <cuda.h>
#include <iostream>
namespace p60 {
// Owner-local driver module. Initialization and function lookup occur before
// graph capture. The caller keeps the module alive until all graphs are gone.
class RouterBinary {
    CUmodule module=nullptr;
    CUfunction warp=nullptr,pair=nullptr;
    int owner=-1,cc=0;
    static void status(CUresult v){
        if(v==CUDA_SUCCESS)return;
        const char *msg=nullptr;cuGetErrorString(v,&msg);
        throw std::runtime_error(std::string("Pascal cubin: ")+(msg?msg:"CUDA driver error"));
    }
    void resolve(CUfunction &fn,const char *symbol){
        status(cuModuleGetFunction(&fn,module,symbol));
        int target=0,registers=0,local=0;
        status(cuFuncGetAttribute(&target,CU_FUNC_ATTRIBUTE_BINARY_VERSION,fn));
        status(cuFuncGetAttribute(&registers,CU_FUNC_ATTRIBUTE_NUM_REGS,fn));
        status(cuFuncGetAttribute(&local,CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,fn));
        require(target==cc,"wrong cubin architecture");
        std::cout<<"router_image symbol="<<symbol<<" target="<<target<<" registers="<<registers
                 <<" local="<<local<<"\n";
    }
public:
    RouterBinary(int device,const std::string &directory):owner(device),cc(capability(device)){
        check(cudaSetDevice(owner));check(cudaFree(nullptr));
        const auto path=directory+"/p60_router_sm"+std::to_string(cc)+".cubin";
        status(cuModuleLoad(&module,path.c_str()));
        try{
            resolve(warp,"pascal_router_warp_v1");resolve(pair,"pascal_router_pair_v1");
        }catch(...){cuModuleUnload(module);module=nullptr;throw;}
    }
    RouterBinary(const RouterBinary&)=delete;
    RouterBinary&operator=(const RouterBinary&)=delete;
    ~RouterBinary(){
        if(module){
            int previous=-1;cudaGetDevice(&previous);cudaSetDevice(owner);cuModuleUnload(module);
            if(previous>=0 && previous!=owner)cudaSetDevice(previous);
        }
    }
    void issue(const Key &k,Choice c,const void *weights,const float *x,float *y,cudaStream_t stream)const{
        require(k.cc==cc && k.binary_router() && weights && x && y && (c.threads==64 || c.threads==128 || c.threads==256),
                "unsupported cubin binding");
        const bool two=c.impl==Kernel::AotPair;
        require(two || c.impl==Kernel::AotRow,"wrong cubin operation");
        void *params[]={&weights,&x,&y};
        const int count=(two?128:256)*32/c.threads;
        status(cuLaunchKernel(two?pair:warp,count,1,1,c.threads,1,1,0,stream,params,nullptr));
    }
};
} // namespace p60
