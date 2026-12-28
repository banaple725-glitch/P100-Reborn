#pragma once
#include "p60_shared.cuh"
#include "p60_gate_lane.cuh"
#include "p60_scalar_tile.cuh"
namespace p60 { namespace fast {
struct SharedRows {
    const half2 *up,*gate;
    const float2 *x;
    float *out;
    Act op;
    float limit;
    half *packet=nullptr;
};
// The two projections only share a read-only input. Neither consumes
// the other. Workers may execute in any block order. The following down
// products consume the two independently typed activation tensors.
template<int Parts,bool Interleave,bool Modulate=false,class Banks>
static __global__ void gate_grid(SharedRows shared,Banks banks,ScalarTile scalar={}){
    if constexpr(Modulate)if(!blockIdx.x){scalar.project<2048>(shared.x);return;}
    const unsigned b=blockIdx.x-unsigned(Modulate);
    const unsigned tile=Interleave?b/(2+Parts):b%128;
    const unsigned part=Interleave?b%(2+Parts):b/128;
    if(part<2){
        const unsigned row=Interleave?tile*2+part:b;
        gate_pair_rows<2048>(row,shared.up,shared.gate,shared.x,shared.out,shared.op,shared.limit,shared.packet);
    }else{
        banks.issue(part-2,tile*4+(threadIdx.x>>5),shared.x);
    }
}
struct SlotGates {
    const half *up,*gate;
    const int *slot;
    half *out;
    Act op;
    float limit;
    __device__ __forceinline__ void issue(int part,unsigned row,const float2 *x)const{
        const int id=slot[part];
        if(id==-1)return;
        gate_row_warp<2048,512,0>(reinterpret_cast<const unsigned*>(up),reinterpret_cast<const unsigned*>(gate),
                    x,out+512*part,id&65535,row,op,limit);
    }
};
}} // namespace p60::fast

