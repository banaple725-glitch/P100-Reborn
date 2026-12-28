#pragma once
#include "p60_hc_five.cuh"
namespace p60 { namespace block_norm {
using five::Compression;
using five::Leaves;
using five::Experts;
// One CTA receives all four planes. Each warp owns one original
// 128-feature subtotal at a time. The final XOR tree consumes the
// same 16 subtotals from shared memory instead of a global barrier.
// Compression blocks issue independent weight loads during this work.
template<int Threads,class Branch>
static __global__ __launch_bounds__(Threads,1) void compress(Compression p,Branch branch){
    static_assert(Threads==256 || Threads==512);
    constexpr int per=512/Threads,rows=Threads/64;
    const int t=threadIdx.x,b=blockIdx.x,lane=t&31;
    const int row=(b-1)*rows+(t>>6),col=t&63;
    __shared__ uint4 panel[1024];
    __shared__ float tiles[64];
    uint4 stripe[16];
    if(!b){
        #pragma unroll
        for(int j=0;j<1024;j+=Threads)
            reinterpret_cast<float2*>(panel)[j+t]=branch.pair(j+t);
        __syncthreads();
        float4 keep[4][per];
        #pragma unroll
        for(int part=0;part<per;++part){
            const int i=part*Threads+t;
            const float4 v=reinterpret_cast<const float4*>(panel)[i];
            #pragma unroll
            for(int plane=0;plane<4;++plane){
                const int j=plane*512+i;
                const float4 a=p.residual[j];
                const float w=2.f*(1.f/(1.f+expf(-p.gain[plane])));
                const auto h=make_float4(__fmaf_rn(v.x,w,a.x),__fmaf_rn(v.y,w,a.y),
                                         __fmaf_rn(v.z,w,a.z),__fmaf_rn(v.w,w,a.w));
                p.post[j]=h;keep[plane][part]=h;
                float sum=0.f;
                sum+=h.x*h.x+h.y*h.y+h.z*h.z+h.w*h.w;
                sum=five::tree_sum(sum);
                if(!lane)tiles[j>>5]=p.tiles[j>>5]=sum;
            }
        }
        __syncthreads();
        #pragma unroll
        for(int plane=0;plane<4;++plane){
            const float sum=five::tree_sum(lane<16?tiles[plane*16+lane]:0.f);
            const float scale=rsqrtf(sum/2048+p.epsilon);
            #pragma unroll
            for(int part=0;part<per;++part){
                const int i=plane*512+part*Threads+t;
                const float4 h=keep[plane][part],g=p.gamma[i];
                const auto y=make_float4((scale*h.x)*g.x,(scale*h.y)*g.y,
                                         (scale*h.z)*g.z,(scale*h.w)*g.w);
                p.normal[i]=y;
                p.packet[2*i]=__floats2half2_rn(y.x,y.y);
                p.packet[2*i+1]=__floats2half2_rn(y.z,y.w);
            }
        }
    }else{
        #pragma unroll
        for(int j=0;j<16;++j)stripe[j]=row<260?__ldcs(p.weights+1024*row+col+64*j):make_uint4(0,0,0,0);
    }
    cooperative_groups::this_grid().sync();
    if(!b)return;
    const auto *packet=reinterpret_cast<const uint4*>(p.packet);
    #pragma unroll
    for(int i=t;i<1024;i+=Threads)panel[i]=__ldcg(packet+i);
    __syncthreads();
    unsigned a[4]={};
    #pragma unroll
    for(int j=0;j<16;++j)hb::accumulate(stripe[j],panel[col+64*j],a);
    float v=five::reduce_quads<8>(hb::pair(a[0]),hb::pair(a[1]),hb::pair(a[2]),hb::pair(a[3]));
    if(!(t&7))tiles[t>>3]=v;
    __syncthreads();
    if(col>=32 || row>=260)return;
    const float sum=five::tree_sum(col<8?tiles[(t>>6)*8+col]:0.f);
    if(!col){
        const float y=.25f*sum+0.f;
        p.scaled[row]=y;
        if(row<256){
            const float h=y/(1.f+expf(-y));
            p.silu[row]=h;p.word[2*five::hc_word(row/2)+(row&1)]=__float2half_rn(h);
        }
    }
}
template<int Threads>struct Schedule {
    static constexpr int blocks=1+(260*64+Threads-1)/Threads;
    template<class Branch>static bool legal(int d){
        int ok=0,mp=0,n=0;
        return cudaDeviceGetAttribute(&ok,cudaDevAttrCooperativeLaunch,d)==cudaSuccess && ok &&
            cudaDeviceGetAttribute(&mp,cudaDevAttrMultiProcessorCount,d)==cudaSuccess &&
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n,compress<Threads,Branch>,Threads,0)==cudaSuccess && n*mp>=blocks;
    }
    template<class Branch>static cudaError_t issue(Compression p,Branch source,cudaStream_t st){
        void *argv[]={&p,&source};
        return cudaLaunchCooperativeKernel((const void*)compress<Threads,Branch>,blocks,Threads,argv,0,st);
    }
};
}}
