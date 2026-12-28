#pragma once
#include "p60_schedule.cuh"
#include "p60_residual.cuh"
#include "p60_runtime.cuh"
#include "p60_hc_panel.cuh"
#include "p60_pair_expand.cuh"
#include <cstring>
#include <cstdlib>

namespace p60 { namespace hc {
// Four independent RMS planes. The input is always FP32. Conversion feeds
// only the compressed projection, and the expansion reuses unrounded FP32.
template<bool Inject=false>
static __global__ void normalize(const float4 *r,const float4 *gamma,float4 *normal,half2 *packed,float eps,
                     const float4 *branch=nullptr,const float *raw=nullptr,float4 *residual=nullptr){
    const int t=threadIdx.x,i=blockIdx.x*512+t,w=t>>5,lane=t&31;
    __shared__ float tile[16];
    float4 v=r[i];
    const float4 g=gamma[i];
    if constexpr(Inject){
        const float4 x=branch[t];
        const float scale=2.f*(1.f/(1.f+expf(-raw[blockIdx.x])));
        v=make_float4(__fmaf_rn(x.x,scale,v.x),__fmaf_rn(x.y,scale,v.y),
                      __fmaf_rn(x.z,scale,v.z),__fmaf_rn(x.w,scale,v.w));
        residual[i]=v;
    }
    float sum=0.f;
    sum+=v.x*v.x+v.y*v.y+v.z*v.z+v.w*v.w;
    sum=fast::sum_xor<32>(sum);
    if(!lane)tile[w]=sum;
    __syncthreads();
    sum=fast::sum_xor<32>(lane<16?tile[lane]:0.f);
    const float s=rsqrtf(sum/2048+eps);
    const float4 z=make_float4((s*v.x)*g.x,(s*v.y)*g.y,(s*v.z)*g.z,(s*v.w)*g.w);
    normal[i]=z;
    packed[2*i]=__floats2half2_rn(z.x,z.y);
    packed[2*i+1]=__floats2half2_rn(z.z,z.w);
}
static __global__ void inject(const float4 *r,const float4 *x,const float *raw,float4 *next){
    const int i=blockIdx.x*128+threadIdx.x;
    const float4 v=x[i%512],a=r[i];
    const float g=2.f*(1.f/(1.f+expf(-raw[i/512])));
    next[i]=make_float4(__fmaf_rn(v.x,g,a.x),__fmaf_rn(v.y,g,a.y),
                        __fmaf_rn(v.z,g,a.z),__fmaf_rn(v.w,g,a.w));
}
struct Weights {
    const float *gamma;
    const half *compress,*expand;
    float epsilon;
};
// The caller owns the stream. Each object binds one set of immutable
// matrices and one live activation. Several objects can share a stream.
class Window {
    const Lane &lane;
    Program p;
    Storage input,gamma,down,up,normal,packet,scaled,silu,word,mixed,resident,cpu,branch,post;
    half *mapped=nullptr;
    float *source=nullptr,*mixed_output=nullptr;
    const float *branch_input=nullptr;
    float eps;
    int rows;
    int stripe=0;
    bool panel=false;
    OrderedLeaves leaves;
    Graph pre,back;
    const Window *previous;
    bool deferred;
    void emit(const Node &op,cudaStream_t q){
        switch(op.chosen.impl){
        case Kernel::PlaneInjectNorm:
            normalize<true><<<4,512,0,q>>>(reinterpret_cast<const float4*>(previous->source),gamma.get<float4>(),
                    normal.get<float4>(),packet.get<half2>(),eps,reinterpret_cast<const float4*>(previous->branch_input),
                    previous->raw(),reinterpret_cast<float4*>(source));
            break;
        case Kernel::PlaneNorm:
            normalize<false><<<4,512,0,q>>>(reinterpret_cast<const float4*>(source),gamma.get<float4>(),normal.get<float4>(),packet.get<half2>(),eps);
            break;
        case Kernel::HcPanel:{
            LayerPanel job{
                reinterpret_cast<const float4*>(previous?previous->source:source),gamma.get<float4>(),
                previous?reinterpret_cast<const float4*>(previous->branch_input):nullptr,
                previous?previous->raw():nullptr,reinterpret_cast<float4*>(source),normal.get<float4>(),
                packet.get<half2>(),eps,down.get<uint4>(),scaled.get<float>(),silu.get<float>(),word.get<half>(),stripe,leaves};
            issue_panel(job,rows,q,(op.key.semantics&1024u)!=0,(op.key.semantics&2048u)!=0);
            break;
        }
        case Kernel::HcRead512:
            hb::linear_hc<64,512><<<rows,64,0,q>>>(down.get<uint4>(),packet.get<uint4>(),
                    scaled.get<float>(),silu.get<float>(),word.get<half>());
            break;
        case Kernel::HcRead1024:
            hb::linear_hc<64,1024><<<rows,64,0,q>>>(down.get<uint4>(),packet.get<uint4>(),
                    scaled.get<float>(),silu.get<float>(),word.get<half>());
            break;
        case Kernel::HcNatural:
            hb::linear_hc<64><<<rows,64,0,q>>>(down.get<uint4>(),packet.get<uint4>(),
                    scaled.get<float>(),silu.get<float>(),word.get<half>());
            break;
        case Kernel::PairExpand:
            hb::paired_expand<true><<<128,256,0,q>>>(up.get<uint4>(),word.get<unsigned>(),
                    normal.get<float>(),mixed_output,nullptr,resident.get<half>(),mapped);
            break;
        case Kernel::HcFourWay:
            hb::vector::publish<true,true,true,8><<<128,256,0,q>>>(up.get<uint4>(),word.get<float2>(),
                    normal.get<float>(),mixed_output,nullptr,resident.get<half>(),mapped);
            break;
        case Kernel::HcInject:
            inject<<<16,128,0,q>>>(reinterpret_cast<const float4*>(source),reinterpret_cast<const float4*>(branch_input),raw(),post.get<float4>());
            break;
        default:throw std::runtime_error("unsupported HC kernel");
        }
        check(cudaGetLastError());
    }
public:
    Window(const Lane &l,const Weights &w,const Registry &db,bool publish,bool residual,float *bound=nullptr,
           float *target=nullptr,const float *response=nullptr,bool final_mix=false,
           const Window *prior=nullptr,bool defer=false,const Program *returns=nullptr)
          :lane(l),eps(w.epsilon),rows(final_mix?256:260),previous(prior),deferred(defer){
        require(!defer || residual,"deferring a missing residual");
        if(previous)require(previous->deferred && previous->lane.device==l.device &&
            previous->lane.stream==l.stream && previous->branch_input && previous->raw() && bound &&
            previous->result()==bound && previous->source!=bound,"invalid HC continuation");
        require(!final_mix || !residual,"a final HC cannot inject a branch");
        require(w.gamma && w.compress && w.expand && eps>0 && std::isfinite(eps),"invalid HC weights");
        const int d=l.device;
        const int cc=query({d,0,0}).cc;
        l.select();
        auto bind=[&](Storage &s,size_t bytes,const char *label,const void *immutable=nullptr){
            s.reserve(d,bytes);
            if(immutable)check(cudaMemcpyAsync(s.p,immutable,bytes,cudaMemcpyHostToDevice,l.stream));
            return p.buffer(d,bytes,s.p,immutable?Dynamic::None:Dynamic::Token,label,immutable!=nullptr);
        };
        int x=bound?p.buffer(d,32768,bound,Dynamic::Token,"hc.residual.in",true):bind(input,32768,"hc.residual");
        source=bound?bound:input.get<float>();
        int g=bind(gamma,32768,"hc.rms",w.gamma);
        // Repack immutable FP16 bytes once. Do not permute the activation or the reduction.
        std::vector<half> stripes;
        if(auto v=std::getenv("P60_HC_STRIPE")){
            stripe=std::strcmp(v,"512")==0?512:std::strcmp(v,"1024")==0?1024:0;
            require(stripe && rows%4==0,"unsupported HC stripe");
            const int n=stripe/sizeof(half);
            stripes.resize(size_t(rows)*8192);
            for(int r=0;r<rows;r+=4)
                for(int i=0;i<8192;i+=n)
                    for(int j=0;j<4;j++)
                        std::memcpy(stripes.data()+matrix::four_row_offset<sizeof(half)>(r+j,i,stripe),w.compress+(r+j)*8192+i,stripe);
        }
        int matrix=bind(down,rows*16384,"hc.down",stripe?stripes.data():w.compress);
        int tiles=bind(up,8192*512,"hc.up.planes");
        {
            Storage staging;staging.reserve(d,8192*512);
            check(cudaMemcpyAsync(staging.p,w.expand,staging.bytes,cudaMemcpyHostToDevice,l.stream));
            hb::planes_layout<<<2048,128,0,l.stream>>>(staging.get<unsigned>(),up.get<uint4>());
            check(cudaGetLastError());check(cudaStreamSynchronize(l.stream));
        }
        int norm=bind(normal,32768,"hc.normal"),a=bind(packet,16384,"hc.packet");
        int logits=bind(scaled,rows*4,"hc.scaled"),h=bind(silu,1024,"hc.silu"),pack=bind(word,512,"hc.word");
        int y=target?p.buffer(d,8192,target,Dynamic::Token,"hc.to_experts",true):bind(mixed,8192,"hc.mixed");
        mixed_output=target?target:mixed.get<float>();
        int local=bind(resident,4096,"hc.published");
        std::vector<int> outputs={y,local};
        if(publish){
            cpu.reserve(-1,4096,true);
            check(cudaHostGetDevicePointer(&mapped,cpu.p,0));
            int page=p.buffer(-1,4096,cpu.p,Dynamic::Token,"hc.cpu",true);
            outputs.push_back(p.map_cpu(d,page,mapped));
        }
        Key k;k.cc=cc;k.align=16;k.op=Op::Norm;k.rows=4;k.columns=k.ld=2048;k.weights=Scalar::F32;
        k.sum=Sum::PlaneRmsF32;k.layout=Layout::HcFourPlanes;k.semantics=4;
        const int start=p.segment(d);
        panel=std::getenv("P60_HC_PANEL")!=nullptr;
        std::vector<int> normalized={x,g};
        if(previous){
            int before=p.buffer(d,32768,previous->source,Dynamic::Token,"hc.previous.residual",true);
            int reply=p.buffer(d,8192,const_cast<float*>(previous->branch_input),Dynamic::Token,"hc.previous.branch",true);
            int gates=p.buffer(d,16,const_cast<float*>(previous->raw()),Dynamic::Token,"hc.previous.coefficients",true);
            normalized={before,reply,gates,g};
            if(!panel)norms::Pair::compile(db,k).add(p,start,normalized,{x,norm,a});
        }else if(!panel)p.add(start,k,db.bind(k),{x,g},{norm,a});
        Key compression=k;compression.op=Op::HcProject;compression.input=compression.weights=Scalar::F16;
        compression.rows=rows;compression.columns=compression.ld=8192;compression.layout=
            stripe==512?Layout::HcStripe512:stripe==1024?Layout::HcStripe1024:Layout::Row;
        compression.sum=Sum::LegacyDenseF16;
        if(panel){
            const bool direct=std::getenv("P60_HC_WARP_PACKET")!=nullptr;
            const bool wide_return=returns && std::getenv("P60_FIVE_RECEIVE");
            if(wide_return)require(!stripe && !direct && rows==260 && five::legal<five::Leaves>(d),
                                  "HC return requires 52 natural-order five-row tiles and four writers");
            else require_panel(d,stripe,rows,returns!=nullptr,direct);
            auto combined=compression;
            combined.input=Scalar::F32;
            combined.semantics=previous?516:260;
            std::vector<int> produced={norm,a,logits,h,pack};
            if(returns){
                leaves.bind(p,*returns,d,normalized,produced);
                combined.semantics=772;combined.shards=4;
            }
            if(wide_return)combined.semantics|=2048u;
            if(direct)combined.semantics|=1024u;
            normalized.push_back(matrix);
            if(previous)produced.push_back(x);
            p.add(start,combined,db.bind(combined),normalized,produced);
        }else p.add(start,compression,db.bind(compression),{a,matrix},{logits,h,pack});
        Key expansion=compression;expansion.op=Op::HcMix;expansion.rows=8192;
        expansion.columns=expansion.ld=256;expansion.layout=Layout::HcFourPlanes;expansion.semantics=8;
        if(std::getenv("P60_PAIR_EXPAND"))expansion.semantics|=256u;
        p.add(start,expansion,db.bind(expansion),{pack,tiles,norm},outputs);
        auto run=[this](const Node &n,cudaStream_t q){emit(n,q);};
        pre.bind(p,start,l,true,run);
        if(residual){
            int r=response?p.buffer(d,8192,const_cast<float*>(response),Dynamic::Token,"hc.from_experts",true):bind(branch,8192,"hc.branch");
            branch_input=response?response:branch.get<float>();
            int z=bind(post,32768,"hc.next");
            // A linked successor owns the sole write of x + gate * response.
            // The buffers remain owned here until the whole span is destroyed.
            if(deferred)return;
            k.op=Op::Residual;
            const int end=p.segment(d);
            p.add(end,k,db.bind(k),{x,r,logits},{z});
            back.bind(p,end,l,true,run);
        }
    }
    ~Window(){cudaSetDevice(lane.device);cudaStreamSynchronize(lane.stream);}
    Window(const Window&)=delete;Window&operator=(const Window&)=delete;
    const Program &program()const{return p;}
    int row_stripe()const{return stripe;}
    bool pair_expand()const{
        return std::any_of(p.ops.begin(),p.ops.end(),[](const Node &n){return n.chosen.impl==Kernel::PairExpand;});
    }
    bool receives()const{return leaves.enabled();}
    int panel_count()const{return panel?1:0;}
    float *residual()const{return source;}
    float *branch_result()const{return branch.p?branch.get<float>():nullptr;}
    const float *normalized()const{return normal.get<float>();}
    const float *activation()const{return mixed_output;}
    const half *packed_activation()const{return resident.get<half>();}
    const half *host_page()const{return static_cast<const half*>(cpu.p);}
    const float *raw()const{return rows==260?scaled.get<float>(256*sizeof(float)):nullptr;}
    float *result()const{return post.p?post.get<float>():nullptr;}
    int encode(cudaStream_t s,bool front){
        if(!front && deferred)return 0;
        return (front?pre:back).append(p,lane,s,[&](const Node &n,cudaStream_t q){emit(n,q);});
    }
    void prepare(Submit q={}){
        q.select(lane);q.issue(pre,p,lane,[&](const Node &n,cudaStream_t q){emit(n,q);});
    }
    bool continuation()const{return previous!=nullptr;}
    void complete(Submit q={}){
        if(deferred)return;
        require(branch_input && post.p,"HC post stage was not bound");
        q.select(lane);q.issue(back,p,lane,[&](const Node &n,cudaStream_t q){emit(n,q);});
    }
};
}}
