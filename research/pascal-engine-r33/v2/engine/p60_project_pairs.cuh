#pragma once
#include "p60_trees.cuh"

namespace p60 { namespace fast {
// A warp owns one or two complete rows. Its low and high halves here
// refer to the original 64-thread logical row, not the width of a warp.
// Never exchange the half2 chains before the last matrix column.
template<int Rows>
static __device__ __forceinline__ void project_at(const uint4 *__restrict__ w,
                                    const uint4 *__restrict__ x,float *__restrict__ out,unsigned first){
    static_assert(Rows==1 || Rows==2);
    const unsigned l=threadIdx.x&31;
    half2 accum[Rows][2][4]{};
    #pragma unroll
    for(int j=0;j<4;++j){
        #pragma unroll
        for(int side=0;side<2;++side){
            const unsigned k=64*j+32*side+l;
            const uint4 x4=__ldg(x+k);
            const unsigned in[4]={x4.x,x4.y,x4.z,x4.w};
            #pragma unroll
            for(int i=0;i<Rows;++i){
                const uint4 m=__ldcs(w+256*(first+i)+k);
                const unsigned a[4]={m.x,m.y,m.z,m.w};
                #pragma unroll
                for(int p=0;p<4;++p)accum[i][side][p]+=unpack_pair(a[p])*unpack_pair(in[p]);
            }
        }
    }
    #pragma unroll
    for(int i=0;i<Rows;++i){
        float total[2];
        #pragma unroll
        for(int side=0;side<2;++side){
            float q[4];
            #pragma unroll
            for(int p=0;p<4;++p){
                const auto a=accum[i][side][p];
                q[p]=sum_xor<8>(__low2float(a)+__high2float(a));
            }
            total[side]=((q[0]+q[2])+(q[1]+q[3]))+0.f;
        }
        float z=total[0]+total[1];
        z+=__shfl_xor_sync(0xffffffffu,z,16);
        z+=__shfl_xor_sync(0xffffffffu,z,8);
        if(!l)out[first+i]=z;
    }
}
template<int Rows>
static __global__ void project_2048(const uint4 *__restrict__ w,const uint4 *__restrict__ x,
                                    float *__restrict__ out){
    project_at<Rows>(w,x,out,(blockIdx.x*4+(threadIdx.x>>5))*Rows);
}
}} // namespace p60::fast

