#pragma once
#include "p60_trees.cuh"
namespace p60 { namespace fast {
// The FP32 activation remains live. Only this consumer previously
// converted the same source to half2 for every projected row.
static __device__ __forceinline__ void shared_value(float *out,half *packet,unsigned i,float v){
    out[i]=v;
    if(packet)packet[i]=__float2half_rn(v);
}
static __device__ __forceinline__ float shared_packet_512(const uint4 *row,const uint4 *packet){
    const unsigned lane=threadIdx.x&31;
    float group[2];
    #pragma unroll
    for(int j=0;j<2;++j){
        const int k=32*j+lane;
        const uint4 a=row[k],b=__ldg(packet+k);
        const unsigned w[4]={a.x,a.y,a.z,a.w},x[4]={b.x,b.y,b.z,b.w};
        float v[4];
        #pragma unroll
        for(int p=0;p<4;++p){
            const half2 h=half2{}+unpack_pair(w[p])*unpack_pair(x[p]);
            v[p]=sum_xor<8>(__low2float(h)+__high2float(h));
        }
        group[j]=((v[0]+v[2])+(v[1]+v[3]))+0.f;
    }
    float total=group[0]+group[1];
    total+=__shfl_xor_sync(0xffffffffu,total,16);
    total+=__shfl_xor_sync(0xffffffffu,total,8);
    return total;
}
static __global__ void shared_packet_rows(const uint4 *w,const uint4 *packet,float *out){
    const unsigned row=blockIdx.x*4+(threadIdx.x>>5);
    const float v=shared_packet_512(w+row*64,packet);
    if(!(threadIdx.x&31))out[row]=v;
}
}} // p60::fast
