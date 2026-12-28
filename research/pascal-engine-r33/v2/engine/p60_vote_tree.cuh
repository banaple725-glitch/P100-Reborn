#pragma once
// Each of eight warps produces one candidate. Operand-specific tie and
// invalid handling stays in the reducer. Only thread zero owns the result.
namespace p60 { namespace collective {
template<class Vote,class Reducer>
static __device__ __forceinline__ Vote elect(Vote x,Reducer op){
    __shared__ Vote group[8];
    int t=threadIdx.x;
    #pragma unroll
    for(int offset=16;offset;offset>>=1)x=op.merge(x,op.next(x,offset));
    if(!(t&31))group[t>>5]=x;
    __syncthreads();
    if(t<32){
        x=t<8?group[t]:op.empty();
        #pragma unroll
        for(int offset=4;offset;offset>>=1)x=op.merge(x,op.next(x,offset));
    }
    return x;
}
}}
