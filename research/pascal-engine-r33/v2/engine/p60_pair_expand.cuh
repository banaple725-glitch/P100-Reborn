#pragma once
// Include after the SM60 half2 dot and four-plane fold primitives.
namespace p60 { namespace hb {
// Expand two features per warp. Both use the same four compressed
// words. Issue their independent weight reads before the first math
// dependency. Keep the FP16 products and the two FP32 fold trees apart.
template<bool Publish>
static __global__ __launch_bounds__(256,3) void paired_expand(
        const uint4 *__restrict__ weights,const unsigned *__restrict__ words,
        const float *__restrict__ norm,float *__restrict__ mixed,float *debug,
        half *resident,half *remote){
    const int t=threadIdx.x,lane=t&31,w=t>>5,base=blockIdx.x*16;
    __shared__ float gates[4][16];
    float z[4];
    if(t<16){
        #pragma unroll
        for(int i=0;i<4;++i)z[i]=__ldg(norm+i*2048+base+t);
    }
    unsigned operand[4];
    uint4 tile[2][4];
    #pragma unroll
    for(int k=0;k<4;++k){
        operand[k]=__ldg(words+32*k+lane);
        #pragma unroll
        for(int j=0;j<2;++j)tile[j][k]=__ldcs(weights+128*(base+w+8*j)+32*k+lane);
    }
    float fold[2][2];
    #pragma unroll
    for(int i=0;i<2;++i){
        #pragma unroll
        for(int j=0;j<2;++j){
            float v[4];
            #pragma unroll
            for(int k=0;k<2;++k){
                const unsigned u=operand[2*i+k];
                unsigned product[4]={};
                accumulate(tile[j][2*i+k],make_uint4(u,u,u,u),product);
                #pragma unroll
                for(int c=0;c<4;++c){
                    const float term=pair(product[c]);
                    v[c]=k?v[c]+term:term;
                }
            }
            const float a=keep<2>(v[0],v[2]),b=keep<2>(v[1],v[3]);
            fold[j][i]=keep<1>(a,b);
        }
    }
    #pragma unroll
    for(int j=0;j<2;++j){
        float a=fold[j][0]+fold[j][1];
        a=(a+__shfl_xor_sync(0xffffffffu,a,4))+0.f;
        a+=__shfl_xor_sync(0xffffffffu,a,16);
        a+=__shfl_xor_sync(0xffffffffu,a,8);
        const float prob=1.f/(1.f+expf(-a));
        if(lane<4){
            gates[lane][w+8*j]=prob;
            if(debug)debug[2048*lane+base+w+8*j]=a;
        }
    }
    __syncthreads();
    if(t<16){
        float out=0.f;
        #pragma unroll
        for(int i=0;i<4;++i)out+=z[i]*gates[i][t];
        const float val=.25f*out;
        mixed[base+t]=val;
        if constexpr(Publish){
            const half unit=__float2half_rn(val);
            resident[base+t]=unit;
            if(remote)remote[base+t]=unit;
        }
    }
}
}} // p60::hb
