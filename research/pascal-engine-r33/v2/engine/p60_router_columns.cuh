#pragma once
#include "p60_legacy_branches.cuh"
#include "p60_registry.hpp"

#include "p60_router_core.cuh"
namespace p60 { namespace fast {
inline void launch_columns(Choice choice,const float *matrix,const float *input,float *scores,cudaStream_t s){
    auto *w=reinterpret_cast<const float4*>(matrix);
    auto *x=reinterpret_cast<const float4*>(input);
    if((uintptr_t(matrix)|uintptr_t(input))&15)throw std::invalid_argument("router column alignment");
    if(choice.threads==64){
        if(choice.impl==Kernel::RouteStream)router_columns<4,true><<<256,64,0,s>>>(w,x,scores);
        else router_columns<4,false><<<256,64,0,s>>>(w,x,scores);
    }else{
        if(choice.impl==Kernel::RouteStream)router_columns<2,true><<<256,128,0,s>>>(w,x,scores);
        else router_columns<2,false><<<256,128,0,s>>>(w,x,scores);
    }
}
}}
