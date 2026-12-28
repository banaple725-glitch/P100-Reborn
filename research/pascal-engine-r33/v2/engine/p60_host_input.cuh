#pragma once
#include "p60_runtime.cuh"
namespace p60 { namespace relay {
// CPU relay payloads can be [rank, activation], [activation, rank],
// [activation, position] or a projected tile. Preserve their bytes and
// alignment, including a final 32-bit cursor. Never dereference a device
// pointer from a foreign context. The plan holds a device alias of a
// host buffer so the write still dominates all mapped readers.
static __global__ void stage_words(const unsigned *page,unsigned *dst,int words){
    const int t=blockIdx.x*blockDim.x+threadIdx.x,quads=words/4;
    if(t<quads)reinterpret_cast<uint4*>(dst)[t]=__ldcv(reinterpret_cast<const uint4*>(page)+t);
    else if(t-quads<words-4*quads)dst[4*quads+t-quads]=__ldcv(page+4*quads+t-quads);
}
struct HostInput {
    Key shape;
    Choice code;
    const unsigned *source;
    unsigned *destination;
    static HostInput bind(Key key,const void *from,void *to){
        require(key.op==Op::TransferIn && from && to &&
                !((reinterpret_cast<uintptr_t>(from)|reinterpret_cast<uintptr_t>(to))&15),"relay page alignment");
        key.layout=Layout::MappedPacket;
        key.semantics=1;
        key.align=16;
        auto choice=lookup(key);
        require(choice.impl==Kernel::MappedWords,"unsupported CPU word span");
        return {key,choice,static_cast<const unsigned*>(from),static_cast<unsigned*>(to)};
    }
    static void copy(const void *from,void *to,int bytes,int threads,cudaStream_t s){
        const int words=bytes/4;
        const int active=words/4+words%4;
        stage_words<<<div_up(active,threads),threads,0,s>>>(static_cast<const unsigned*>(from),
            static_cast<unsigned*>(to),words);
    }
    void issue(cudaStream_t s)const{copy(source,destination,shape.columns,code.threads,s);}
};
}} // p60::relay
