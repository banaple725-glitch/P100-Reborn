#pragma once
#include <cuda_fp16.h>
#include "p60_registry.hpp"
namespace p60 {
// Each address is a borrowed view on exactly one CUDA device. No device
// may dereference another device's address. Leading dimensions and the
// expert stride count FP16 elements, not bytes. This view owns no storage.
struct GroupedView {
    int device,first,count,hidden,width;
    const half *gate,*up,*down;
    size_t expert_stride;
    const int *logical=nullptr;
    const Slot *slots=nullptr;
    int total=0;
    int expert_at(int row)const{
        require(row>=0 && row<count,"grouped row range");
        return logical?logical[first+row]:first+row;
    }
    struct Matrix {const half* tensor; int rows,ld;};
    struct Weights {Matrix gate,up,down;};
    Weights at(int expert) const {
        if(logical)require(expert>=0 && expert<total && slots[expert].device==device,
                            "foreign expert in grouped view");
        const int row=logical?slots[expert].local:expert-first;
        require(row>=0 && row<count && expert_at(row)==expert,"expert mapping");
        const size_t delta=size_t(row)*expert_stride;
        return {{gate+delta,width,hidden},{up+delta,width,hidden},{down+delta,hidden,width}};
    }
};
} // namespace p60
