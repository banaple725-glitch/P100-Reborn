#pragma once
namespace p60 {namespace relay {
// One warp publishes the immutable 4 IDs / 4 probabilities / 8 byte IDs /
// 8 masks. Only this layout requires exactly eight routing decisions.
// Rank order stays the order of the softmax selection, including ties.
template<unsigned Banks>
static __device__ __forceinline__ void rank_line(int expert,float prob,int *owner,unsigned *line){
    static_assert(Banks>=4 && Banks<=6);
    constexpr unsigned lanes=0xffffffffu,valid=255u;
    const unsigned l=threadIdx.x&31u,part=(unsigned(expert)*Banks)>>8;
    const unsigned b0=__ballot_sync(lanes,(part&1)!=0);
    const unsigned b1=__ballot_sync(lanes,(part&2)!=0);
    const unsigned b2=__ballot_sync(lanes,(part&4)!=0);
    auto group=[&](unsigned p){
        return valid & (p&1?b0:~b0) & (p&2?b1:~b1) & (p&4?b2:~b2);
    };
    const unsigned before=(1u<<l)-1;
    const unsigned at=__popc(group(part)&before);
    const unsigned first=__ballot_sync(lanes,at<2)&valid;
    const unsigned second=__ballot_sync(lanes,at==1)&valid;
    const unsigned third=__ballot_sync(lanes,at==2)&valid;
    const unsigned fourth=__ballot_sync(lanes,at==3)&valid;
    // At eight remote rows keep the first second row on the owner.
    // Otherwise take third rows in their original order up to six. A
    // concentrated distribution can still need the fourth remote row.
    const unsigned extra=__ballot_sync(lanes,unsigned(__popc(first))+unsigned(__popc(before&third))<6u);
    unsigned remote=first|(extra&third);
    remote^=first==valid?second&-second:0u;
    remote|=__popc(remote)<4?fourth:0u;
    const unsigned shift=(l&3u)*8u;
    unsigned ids=(unsigned(expert)&255u)<<shift, masks=(group(l)&remote)<<shift;
    ids|=__shfl_xor_sync(lanes,ids,1);
    masks|=__shfl_xor_sync(lanes,masks,1);
    ids|=__shfl_xor_sync(lanes,ids,2);
    masks|=__shfl_xor_sync(lanes,masks,2);
    const unsigned offset=(l&1u)*4u;
    const unsigned idword=__shfl_sync(lanes,ids,offset);
    const unsigned maskword=__shfl_sync(lanes,masks,offset);
    const unsigned pword=__shfl_sync(lanes,__float_as_uint(prob),l&3u);
    const unsigned value=l<4?unsigned(expert):l<8?pword:l<10?idword:maskword;
    if(l<12)line[l]=value;
    unsigned rows=valid^remote;
    #pragma unroll
    for(unsigned j=0;j<3;++j)if(l>j)rows&=rows-1;
    const int r=__ffs(rows)-1,id=__shfl_sync(lanes,expert,r&31);
    if(l<5)owner[l]=l==4?int(remote):rows?(r<<16)|id:-1;
}
}}
