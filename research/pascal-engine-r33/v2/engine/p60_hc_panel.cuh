#pragma once
#include "p60_hc_fp16.cuh"
#include <cooperative_groups.h>
#include "p60_quartet_lanes.cuh"
namespace p60 { namespace five {using fast::reduce_quads;using fast::hc_word;}}
#include "p60_hc_five.cuh"
namespace p60 { namespace hc {
struct OrderedLeaves {
    const float2 *own=nullptr,*remote=nullptr;
    float *result=nullptr;
    bool enabled()const{return own!=nullptr;}
    void bind(Program &p,const Program &src,int d,std::vector<int> &in,std::vector<int> &out){
        const auto &op=src.ops.back();
        require(op.key.op==Op::Join && op.chosen.impl==Kernel::SectionJoin && op.key.sum==Sum::OrderedF32 &&
                op.key.shards==4 && op.key.rows==2048 && op.device==d && op.input.size()==4 &&
                op.output.size()==1 && in.size()==4,"incompatible plane return");
        const auto &original=src.buffers.at(op.output.front());
        int branch=in.at(1);
        require(p.buffers.at(branch).address==original.address && original.bytes==8192,"different join output");
        result=static_cast<float*>(original.address);
        in.erase(in.begin()+1);out.push_back(branch);
        for(int i=0;i<4;++i){
            const auto &v=src.buffers.at(op.input[i]);
            require(v.device==d && v.bytes==2048*sizeof(float2) && ((v.pinned_view>=0)==(i!=0)),
                    "four-leaf join layout");
            auto *ptr=static_cast<const float2*>(v.address);
            if(!i)own=ptr;
            else if(i==1)remote=ptr;
            else require(ptr==remote+2048*(i-1),"noncontiguous return pages");
            in.push_back(p.import_view(src,op.input[i]));
        }
    }
};
struct LayerPanel {
    const float4 *residual,*gamma,*branch;
    const float *gates;
    float4 *post,*normal;
    half2 *packed;
    float epsilon;
    const uint4 *weights;
    float *scaled,*silu;
    half *word;
    int stripe;
    OrderedLeaves leaves;
};
// A producer owns a whole plane. Its eight physical warps cover the 16
// original groups in two rounds. Hence no global barrier is needed to
// compute the four RMS factors, even with an injected residual.
static __device__ __forceinline__ void prepare_plane(LayerPanel p,int plane){
    const int t=threadIdx.x,w=t>>5,l=t&31;
    __shared__ float partial[16];
    const float gain=p.branch?2.f*(1.f/(1.f+expf(-p.gates[plane]))):0.f;
    float4 x[2],g[2];
    #pragma unroll
    for(int r=0;r<2;++r){
        int col=t+256*r,i=plane*512+col;
        float4 a=p.residual[i];
        g[r]=p.gamma[i];
        if(p.branch){
            const float4 b=p.branch[col];
            a=make_float4(__fmaf_rn(b.x,gain,a.x),__fmaf_rn(b.y,gain,a.y),
                          __fmaf_rn(b.z,gain,a.z),__fmaf_rn(b.w,gain,a.w));
            p.post[i]=a;
        }
        x[r]=a;
        float v=0.f;
        v+=a.x*a.x+a.y*a.y+a.z*a.z+a.w*a.w;
        v=fast::sum_xor<32>(v);
        if(!l)partial[8*r+w]=v;
    }
    __syncthreads();
    float sum=fast::sum_xor<32>(l<16?partial[l]:0.f);
    float factor=rsqrtf(sum/2048+p.epsilon);
    #pragma unroll
    for(int r=0;r<2;++r){
        int i=plane*512+t+256*r;
        auto v=x[r],a=g[r];
        const float4 z=make_float4((factor*v.x)*a.x,(factor*v.y)*a.y,(factor*v.z)*a.z,(factor*v.w)*a.w);
        p.normal[i]=z;
        p.packed[2*i]=__floats2half2_rn(z.x,z.y);
        p.packed[2*i+1]=__floats2half2_rn(z.z,z.w);
    }
}
// For an ordered four-leaf return, the first eight blocks own one
// subtree each. The other blocks fetch exactly the same compression
// rows as the unfused path. Scaled logits are dead until barrier two,
// so their first 64 floats hold the per-plane RMS partials.
static __device__ __forceinline__ float4 receive_segment(LayerPanel p,int t,int b){
    __shared__ float4 stripe[64];
    const int i=b*256+t,plane=(t>>5)&3,lane=t&31,segment=b*2+(t>>7);
    const auto *remote=p.leaves.remote;
    const auto a=p.leaves.own[i],m=__ldcv(remote+i),c=__ldcv(remote+i+2048),d=__ldcv(remote+i+4096);
    const float v=((a.x+c.x)+(m.x+d.x))+((a.y+c.y)+(m.y+d.y));
    p.leaves.result[i]=v;
    reinterpret_cast<float*>(stripe)[t]=v;
    __syncthreads();
    const float gate=2.f*(1.f/(1.f+expf(-p.gates[plane])));
    const int j=plane*512+segment*32+lane;
    const float4 x=stripe[(t&128)/4+lane],r=p.residual[j];
    const float4 z=make_float4(__fmaf_rn(x.x,gate,r.x),__fmaf_rn(x.y,gate,r.y),
                               __fmaf_rn(x.z,gate,r.z),__fmaf_rn(x.w,gate,r.w));
    p.post[j]=z;
    float sum=0.f;
    sum+=z.x*z.x+z.y*z.y+z.z*z.z+z.w*z.w;
    sum=fast::sum_xor<32>(sum);
    if(!lane)p.scaled[16*plane+segment]=sum;
    return z;
}
template<int Stripe,bool Receive,bool Direct>
static __global__ void compress_four(LayerPanel p){
    constexpr int Producers=Receive?8:4;
    const unsigned b=blockIdx.x,t=threadIdx.x,c=Direct?quartet::column(t):t&63;
    const unsigned row=b<Producers?0:(b-Producers)*4+(Direct?quartet::row(t):t>>6);
    uint4 weight[16];
    float4 z{};
    if(b<Producers){
        if constexpr(Receive)z=receive_segment(p,t,b);
        else prepare_plane(p,b);
    }else{
        #pragma unroll
        for(unsigned r=0;r<16;++r){
            unsigned col=64*r+c;
            const unsigned at=matrix::four_row_offset<sizeof(uint4)>(row,col,Stripe);
            weight[r]=__ldcs(p.weights+at);
        }
    }
    if constexpr(Receive){
        cooperative_groups::this_grid().sync();
        if(b<Producers){
            unsigned lane=t&31,plane=(t>>5)&3,segment=b*2+(t>>7);
            const float sum=fast::sum_xor<32>(lane<16?p.scaled[16*plane+lane]:0.f);
            const float f=rsqrtf(sum/2048+p.epsilon);
            const int j=plane*512+segment*32+lane;
            const float4 g=p.gamma[j];
            const float4 y=make_float4((f*z.x)*g.x,(f*z.y)*g.y,(f*z.z)*g.z,(f*z.w)*g.w);
            p.normal[j]=y;
            p.packed[2*j]=__floats2half2_rn(y.x,y.y);
            p.packed[2*j+1]=__floats2half2_rn(y.z,y.w);
        }
    }
    cooperative_groups::this_grid().sync();
    if(b<Producers)return;
    __shared__ float warp[32];
    auto *src=reinterpret_cast<const uint4*>(p.packed);
    unsigned accum[4]={};
    if constexpr(Direct){
        #pragma unroll
        for(int j=0;j<16;++j)hb::accumulate(weight[j],quartet::read(src,c,j),accum);
    }else{
        __shared__ uint4 panel[1024];
        #pragma unroll
        for(int j=0;j<1024;j+=256)panel[t+j]=__ldcg(src+t+j);
        __syncthreads();
        #pragma unroll
        for(int j=0;j<16;++j)hb::accumulate(weight[j],panel[c+j*64],accum);
    }
    float v=fast::reduce_quads<8>(hb::pair(accum[0]),hb::pair(accum[1]),hb::pair(accum[2]),hb::pair(accum[3]));
    float sum;
    if constexpr(Direct){
        if(!quartet::finish(t,v,warp,sum))return;
    }else{
        if(!(t&7))warp[t>>3]=v;
        __syncthreads();
        if(c>=32)return;
        sum=c<8?warp[(t>>6)*8+c]:0.f;
        #pragma unroll
        for(int d=16;d;d>>=1)sum+=__shfl_xor_sync(0xffffffffu,sum,d);
        if(c)return;
    }
    {
        const float z=.25f*sum+0.f;
        p.scaled[row]=z;
        if(row<256){
            const float y=z/(1.f+expf(-z));
            p.silu[row]=y;
            p.word[2*fast::hc_word(row/2)+(row&1)]=__float2half_rn(y);
        }
    }
}
template<bool Receive,bool Direct>inline auto panel_geometry(int stripe){
    return stripe==512?compress_four<512,Receive,Direct>:stripe==1024?compress_four<1024,Receive,Direct>:compress_four<0,Receive,Direct>;
}
inline auto panel_code(int stripe,bool receive,bool direct){
    if(direct)return receive?panel_geometry<true,true>(stripe):panel_geometry<false,true>(stripe);
    return receive?panel_geometry<true,false>(stripe):panel_geometry<false,false>(stripe);
}
inline void require_panel(int d,int stripe,int rows,bool receive,bool direct){
    int sm=0,active=0,ok=0;
    check(cudaDeviceGetAttribute(&ok,cudaDevAttrCooperativeLaunch,d));
    check(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,d));
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,panel_code(stripe,receive,direct),256,0));
    require(ok && rows%4==0 && active*sm>=(receive?8:4)+rows/4,"cannot launch four-row HC panel");
}
inline void issue_panel(LayerPanel args,int rows,cudaStream_t stream,bool direct,bool rows5){
    if(rows5){
        const auto &p=args;
        // Scratch in the first 64 logits is dead before the second grid fence.
        five::Compression desc{p.residual,p.gamma,p.gates,p.post,p.normal,p.scaled,p.packed,
                              p.epsilon,p.weights,p.scaled,p.silu,p.word};
        check(five::issue(desc,five::Leaves{p.leaves.own,p.leaves.remote,p.leaves.result},stream));
        return;
    }
    void *argv[]={&args};
    check(cudaLaunchCooperativeKernel((const void*)panel_code(args.stripe,args.leaves.enabled(),direct),(args.leaves.enabled()?8:4)+rows/4,256,argv,0,stream));
}
}} // p60::hc
