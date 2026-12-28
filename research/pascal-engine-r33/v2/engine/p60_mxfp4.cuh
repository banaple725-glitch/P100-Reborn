#pragma once
// SPDX-License-Identifier: MIT
// Integer binary16 conversion adapted from Dot's Phase I reference
// mxfp4_fp16.mjs, memory revision 3b25484. This table describes a numeric
// format only. Its indices are source bytes, never model-specific values.
#include <array>
namespace p60 { namespace weights {
using Counts=std::array<unsigned long long,6>;
inline const std::array<unsigned,4096> &format_table(){
    static const auto entries=[](){
        std::array<unsigned,4096> out{};
        const int twice[]={0,1,2,3,4,6,8,12};
        for(int scale=0;scale<256;scale++)for(int code=0;code<16;code++){
            int n=twice[code&7],sign=(code&8)<<12;
            unsigned v=0,kind=0;
            if(scale==255){v=0x7e00;sign=0;kind=5;}
            else if(n){
                int high=n>=8?3:n>=4?2:n>=2?1:0;
                int power=scale-128,e=power+high;
                if(e>=16){v=0x7c00;kind=4;}
                else if(e>=-14)v=((e+15)<<10)|((n<<(10-high))-1024);
                else{
                    double units=std::ldexp(double(n),power+24);
                    unsigned whole=unsigned(units);
                    double rem=units-whole;
                    v=whole+(rem>.5 || (rem==.5 && (whole&1u)));
                    if(!v)kind=3;
                    else if(v!=units)kind=2;
                }
            }
            out[16*scale+code]=(kind<<16)|sign|v;
        }
        return out;
    }();
    return entries;
}
static __global__ void expand_e2m1(const unsigned *bytes,const unsigned char *scales,
                                    uint4 *dst,int words,const unsigned *table,unsigned long long *bad){
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=words)return;
    unsigned src=__ldg(bytes+t);
    const unsigned *band=table+16u*__ldg(scales+(t>>2));
    unsigned pair[4];
    #pragma unroll
    for(int j=0;j<4;++j){
        unsigned lo=__ldg(band+((src>>(8*j))&15u)),hi=__ldg(band+((src>>(8*j+4))&15u));
        if(lo>>16)atomicAdd(bad+(lo>>16),1ull);
        if(hi>>16)atomicAdd(bad+(hi>>16),1ull);
        pair[j]=(lo&65535u)|(hi<<16);
    }
    dst[t]=make_uint4(pair[0],pair[1],pair[2],pair[3]);
}
}} // p60::weights

