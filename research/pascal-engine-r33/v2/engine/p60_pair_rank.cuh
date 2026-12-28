#pragma once
namespace p60 {namespace fast {
// Each key is unique among the live items. The low five bits encode
// reverse insertion order, so equal softmax scores retain their ID order.
// XOR visits each other lane exactly once, with no sorting network or
// exchanges that depend on the result of a previous comparison.
template<unsigned N>
static __device__ __forceinline__ unsigned ordered_rank(unsigned key){
    static_assert(N==32 || N==16);
    unsigned a=0,b=0,c=0,d=0;
    #pragma unroll
    for(unsigned i=0;i<N;i+=4){
        if(i)a+=unsigned(__shfl_xor_sync(0xffffffffu,key,i)>key);
        b+=unsigned(__shfl_xor_sync(0xffffffffu,key,i+1)>key);
        c+=unsigned(__shfl_xor_sync(0xffffffffu,key,i+2)>key);
        d+=unsigned(__shfl_xor_sync(0xffffffffu,key,i+3)>key);
    }
    return (a+b)+(c+d);
}
template<unsigned Limit>
static __device__ __forceinline__ void place_key(unsigned lane,unsigned live,unsigned delta,
          const int *ids,const float *values,int *chosen,float *bests){
    const unsigned point=lane<live?((delta<<5)|(31u-lane)):0u;
    const unsigned rank=live<=16?ordered_rank<16>(point):ordered_rank<32>(point);
    if(lane<live && rank<Limit){chosen[rank]=ids[lane];bests[rank]=values[lane];}
}
}} // namespace p60::fast
