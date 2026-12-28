#pragma once
#include <cooperative_groups.h>
namespace p60 { namespace five {
// 4 producers publish disjoint spans of 512 features. Each of the
// 52 consumers owns 5 complete rows, with no partial row or dummy fetch.
// Warp and lane identity within a 64-lane row do not change.
struct Compression {
    const float4 *residual,*gamma;
    const float *gain;
    float4 *post,*normal;
    float *tiles;
    half2 *packet;
    float epsilon;
    const uint4 *weights;
    float *scaled,*silu;
    half *word;
};
struct Leaves {
    const float2 *own,*remote;
    float *output;
    static __device__ __forceinline__ float combine(float2 a,float2 b,float2 c,float2 d){
        return ((a.x+c.x)+(b.x+d.x))+((a.y+c.y)+(b.y+d.y));
    }
    __device__ __forceinline__ float2 pair(int i)const{
        const auto *source=reinterpret_cast<const float4*>(remote);
        const float4 a=reinterpret_cast<const float4*>(own)[i];
        const float4 b=__ldcv(source+i),c=__ldcv(source+i+1024),d=__ldcv(source+i+2048);
        const float2 z=make_float2(
            combine(make_float2(a.x,a.y),make_float2(b.x,b.y),make_float2(c.x,c.y),make_float2(d.x,d.y)),
            combine(make_float2(a.z,a.w),make_float2(b.z,b.w),make_float2(c.z,c.w),make_float2(d.z,d.w)));
        reinterpret_cast<float2*>(output)[i]=z;
        return z;
    }
};
struct Experts {
    const float2 *shared,*remote,*local;
    const float *gate,*weights;
    __device__ __forceinline__ float2 pair(int i)const{
        const unsigned mask=__float_as_uint(reinterpret_cast<const float*>(local)[8*2048+1]);
        const float2 a=(mask&1u?remote:local)[i];
        const float2 s=shared[i];
        const float p=1.f/(1.f+expf(-gate[0]));
        float2 z=make_float2(__fmul_rn(a.x,weights[0]),__fmul_rn(a.y,weights[0]));
        #pragma unroll
        for(int j=1;j<8;++j){
            const float2 v=(mask&(1u<<j)?remote:local)[1024*j+i];
            z.x=__fmaf_rn(v.x,weights[j],z.x);
            z.y=__fmaf_rn(v.y,weights[j],z.y);
        }
        return make_float2(__fadd_rn(z.x,__fmul_rn(s.x,p)),__fadd_rn(z.y,__fmul_rn(s.y,p)));
    }
};
static __device__ __forceinline__ float tree_sum(float x){
    #pragma unroll
    for(int i=16;i;i>>=1)x+=__shfl_xor_sync(0xffffffffu,x,i);
    return x;
}
template<class Branch>
static __global__ __launch_bounds__(320,1) void compress(Compression p,Branch source){
    const int b=blockIdx.x,t=threadIdx.x,lane=t&31,plane=(t>>5)&3;
    const int row=(b-4)*5+(t>>6),col=t&63;
    const int first=4*b+(t>>7);
    __shared__ float4 mixed[128];
    __shared__ uint4 panel[1024];
    __shared__ float warp[40];
    float4 z[2],g[2];
    uint4 stripe[16];
    if(b<4){
        if(t<256)reinterpret_cast<float2*>(mixed)[t]=source.pair(b*256+t);
        __syncthreads();
        if(t<256){
            const float w=2.f*(1.f/(1.f+expf(-p.gain[plane])));
            #pragma unroll
            for(int k=0;k<2;++k){
                const int part=first+2*k,i=plane*512+part*32+lane;
                const float4 v=mixed[(t&128)/4+lane+64*k],a=p.residual[i];
                g[k]=p.gamma[i];
                auto h=make_float4(__fmaf_rn(v.x,w,a.x),__fmaf_rn(v.y,w,a.y),
                                   __fmaf_rn(v.z,w,a.z),__fmaf_rn(v.w,w,a.w));
                z[k]=h;p.post[i]=h;
                float sum=0.f;
                sum+=h.x*h.x+h.y*h.y+h.z*h.z+h.w*h.w;
                sum=tree_sum(sum);
                if(!lane)p.tiles[plane*16+part]=sum;
            }
        }
    }else{
        #pragma unroll
        for(int j=0;j<16;++j)stripe[j]=__ldcs(p.weights+1024*row+col+64*j);
    }
    cooperative_groups::this_grid().sync();
    if(b<4 && t<256){
        const float sum=tree_sum(lane<16?p.tiles[plane*16+lane]:0.f);
        const float scale=rsqrtf(sum/2048+p.epsilon);
        #pragma unroll
        for(int k=0;k<2;++k){
            const int i=plane*512+(first+2*k)*32+lane;
            auto h=z[k],v=g[k];
            const float4 y=make_float4((scale*h.x)*v.x,(scale*h.y)*v.y,
                                       (scale*h.z)*v.z,(scale*h.w)*v.w);
            p.normal[i]=y;
            p.packet[2*i]=__floats2half2_rn(y.x,y.y);
            p.packet[2*i+1]=__floats2half2_rn(y.z,y.w);
        }
    }
    cooperative_groups::this_grid().sync();
    if(b<4)return;
    auto *x=reinterpret_cast<const uint4*>(p.packet);
    #pragma unroll
    for(int i=t;i<1024;i+=320)panel[i]=__ldcg(x+i);
    __syncthreads();
    unsigned a[4]={};
    #pragma unroll
    for(int j=0;j<16;++j)hb::accumulate(stripe[j],panel[col+64*j],a);
    float v=reduce_quads<8>(hb::pair(a[0]),hb::pair(a[1]),hb::pair(a[2]),hb::pair(a[3]));
    if(!(t&7))warp[t>>3]=v;
    __syncthreads();
    if(col>=32)return;
    const float sum=tree_sum(col<8?warp[(t>>6)*8+col]:0.f);
    if(!col){
        const float y=.25f*sum+0.f;
        p.scaled[row]=y;
        if(row<256){
            const float h=y/(1.f+expf(-y));
            p.silu[row]=h;p.word[2*hc_word(row/2)+(row&1)]=__float2half_rn(h);
        }
    }
}
template<class Branch>inline bool legal(int d){
    int ok=0,mp=0,n=0;
    return cudaDeviceGetAttribute(&ok,cudaDevAttrCooperativeLaunch,d)==cudaSuccess && ok &&
        cudaDeviceGetAttribute(&mp,cudaDevAttrMultiProcessorCount,d)==cudaSuccess &&
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n,compress<Branch>,320,0)==cudaSuccess && n*mp>=56;
}
template<class Branch>inline cudaError_t issue(Compression p,Branch source,cudaStream_t st){
    void *argv[]={&p,&source};
    return cudaLaunchCooperativeKernel((const void*)compress<Branch>,56,320,argv,0,st);
}
}} // namespace p60::five
