#pragma once
#include "p60_attention.cuh"
#include "p60_projection_pack.cuh"
namespace p60 {
struct TextRecurrent {
    int capacity=0;
    float eps=0;
    int keys=16,heads=32;
    static TextRecurrent parse(const std::string &line){
        TextRecurrent a;std::istringstream in(line);
        require(bool(in>>a.capacity>>a.eps) && a.capacity>0 && a.capacity<=INT_MAX-256 &&
                std::isfinite(a.eps) && a.eps>0,"text GDN descriptor");
        in>>std::ws;
        if(!in.eof()){
            std::string tail;
            require(bool(in>>a.keys>>a.heads) && !(in>>tail),"text GDN head counts");
        }
        a.mixer().validate();
        return a;
    }
    MixerSpec mixer()const{return {Attention::GDN,heads,keys,128,capacity,1.f/std::sqrt(128.f)};}
    int width()const{return heads*128;}
    int channels()const{return width()+2*keys*128;}
    uint64_t state_bytes()const{return 4ull*(3ull*channels()+128ull*width());}
    static bool direct_front(){return std::getenv("P60_JOIN_HISTORY")!=nullptr;}
    uint64_t resident_bytes(int h)const{
        const uint64_t q=channels(),v=width(),n=heads;
        const uint64_t matrices=2ull*(q+2*v+2*n)*h;
        const uint64_t params=4ull*(2*h+2*n+4*q+128);
        const uint64_t common=4ull*(1+q+4*h+v+2*n);
        const uint64_t front=4ull*(h+(direct_front()?q:2*q)+2*v+2*n);
        return matrices+params+common+front+state_bytes();
    }
};
namespace text {
template<bool Mapped=false>static __device__ __forceinline__ void step_coefficients(const float *alpha,const float *b,const float *bias,
                                       const float *a,float *decay,float *beta,int count,int t){
    if(t>=count)return;
    // ssm_a already contains the trained negative exponential. Do not apply
    // another exponential until the recurrent update consumes log_decay.
    const float av=Mapped?__ldcv(alpha+t):alpha[t];
    const float bv=Mapped?__ldcv(b+t):b[t];
    const float x=__fadd_rn(av,bias[t]);
    decay[t]=__fmul_rn(a[t],x>20.f?x:log1pf(expf(x)));
    beta[t]=1.f/(1.f+expf(-bv));
}
static __global__ void gdn_coefficients(const float *alpha,const float *b,const float *bias,
                                       const float *a,float *decay,float *beta,int count){
    const int t=blockIdx.x*blockDim.x+threadIdx.x;
    step_coefficients(alpha,b,bias,a,decay,beta,count,t);
}
static __device__ __forceinline__ void write_head(float value,float *q,float *k,float *v,
                                                   float eps,int keys,int z,int t){
    if(z>=2*keys){
        if(t<128)v[(z-2*keys)*128+t]=value;
        return;
    }
    __shared__ float tmp[8];
    float ss=kernels::block_value<false>(__fmul_rn(value,value),tmp);
    // Original graph: RMS(x, epsilon / D) followed by scale 1/sqrt(D).
    if(t<128){
        const float inv=1.f/sqrtf(ss/128.f+eps/128.f);
        float *dst=z<keys?q:k;
        dst[(z<keys?z:z-keys)*128+t]=__fmul_rn(__fmul_rn(value,inv),1.f/sqrtf(128.f));
    }
}
static __global__ void gdn_l2(const float *x,float *q,float *k,float *v,float eps,int keys){
    const int t=threadIdx.x,z=blockIdx.x;
    write_head(t<128?x[z*128+t]:0.f,q,k,v,eps,keys,z,t);
}
// A head owns disjoint four-tap history. Keep the original full 256-thread
// reduction and zero high half on Q/K. V heads need no reduction. Extra
// blocks only read alpha/beta and never depend on any head in this grid.
static __global__ void advance_heads(float *history,const float *input,const float4 *taps,
                                    const float *alpha,const float *pre_beta,const float *bias,const float *a,
                                    float *q,float *k,float *v,float *decay,float *beta,
                                    float eps,int keys,int heads){
    const int z=blockIdx.x,t=threadIdx.x,groups=2*keys+heads;
    if(z>=groups){
        step_coefficients(alpha,pre_beta,bias,a,decay,beta,heads,(z-groups)*256+t);
        return;
    }
    float value=t<128?kernels::advance4(history,input,taps,z*128+t):0.f;
    write_head(value,q,k,v,eps,keys,z,t);
}
// The owner has a contiguous QKV prefix. Helpers have written every
// remaining FP32 row to non-overlapping ranges of one CPU page. The
// original per-helper completion events must precede this kernel.
static __global__ void advance_page(float *history,const float *local,const float4 *taps,
        const float *page,const float *bias,const float *a,float *q,float *k,float *v,
        float *decay,float *beta,float *gate,float eps,int keys,int heads,int cut){
    const int z=blockIdx.x,t=threadIdx.x,groups=2*keys+heads;
    const int width=heads*128;
    if(z>=groups){
        const auto *remote_gate=page+(groups*128-cut);
        const int i=256*(z-groups)+t;
        if(i<width)gate[i]=__ldcv(remote_gate+i);
        if(i<heads)step_coefficients<true>(remote_gate+width,remote_gate+width+heads,bias,a,decay,beta,heads,i);
        return;
    }
    const int i=z*128+t;
    float sample=0.f;
    if(t<128){
        const float x=i<cut?local[i]:__ldcv(page+(i-cut));
        sample=kernels::advance_sample(history,x,taps,i);
    }
    write_head(sample,q,k,v,eps,keys,z,t);
}
static __global__ void gdn_norm_gate(const float *mix,const float *weight,const float *z,float *out,float eps){
    const int t=threadIdx.x,index=blockIdx.x*128+t;
    __shared__ float tmp[8];
    const float value=t<128?mix[index]:0.f;
    const float ss=kernels::block_value<false>(__fmul_rn(value,value),tmp);
    if(t<128){
        const float norm=__fmul_rn(__fmul_rn(value,1.f/sqrtf(ss/128.f+eps)),weight[t]);
        out[index]=__fmul_rn(norm,kernels::act(z[index],Act::Silu));
    }
}
}
struct GdnFront {
    TextRecurrent spec;
    int row_cut=0;
    int group=-1,first=-1,end=-1,gate=-1,scale=-1;
    Storage gamma,wqkv,wz,wa,wb,taps,dt,coeff,rms;
    Storage norm,qkv,z,alpha,pre_beta,history,conv,gated;
    void prepare(Program &p,const Registry &db,text::RowTeam &team,int &pre,int d,int cc,int h,const TextRecurrent &a,
                 FileBank &file,cudaStream_t stream,int residual,int q,int k,int v,int decay,int beta){
        spec=a;group=pre;first=int(p.ops.size());
        const int channels=a.channels(),width=a.width(),heads=a.heads;
        require(size_t(h)*channels<=INT_MAX,"GDN projection dimensions");
        auto constant=[&](Storage &buffer,size_t count,const char *name,Scalar t){
            buffer.reserve(d,count*LayerSpec::item(t));file.put_tensor(name,t,buffer);
            return p.buffer(d,buffer.bytes,buffer.p,Dynamic::None,name,true);
        };
        auto scratch=[&](Storage &buffer,size_t count,const char *name){
            buffer.reserve(d,count*4);
            return p.buffer(d,buffer.bytes,buffer.p,Dynamic::Token,name);
        };
        auto add=[&](Op op,int n,int rows,Scalar type,std::vector<int> in,std::vector<int> out){
            Key key;key.cc=cc;key.op=op;key.align=16;key.weights=type;key.columns=key.ld=n;key.rows=rows;
            p.add(pre,key,db.bind(key),std::move(in),std::move(out));
        };
        int g=constant(gamma,h,"norm_before",Scalar::F32);
        int shape=constant(taps,4ull*channels,"conv_taps",Scalar::F32);
        int bias=constant(dt,heads,"step_bias",Scalar::F32);
        int ca=constant(coeff,heads,"decay_coefficient",Scalar::F32);
        scale=constant(rms,128,"gdn_norm",Scalar::F32);
        int nx=scratch(norm,h,"gdn.normalized");
        int raw,alpha_id,beta_id;
        if(std::getenv("P60_STACK_PROJECTIONS")){
            if(a.direct_front() && std::getenv("P60_MERGE_DELTA"))team.merge_limit=channels;
            auto ids=text::stacked_projection(p,db,team,pre,d,cc,h,file,residual,g,nx,wqkv,qkv,"projection.stack.gdn",{
                {"qkv_projection",channels,"gdn.qkv"},
                {"gate_projection",width,"gdn.z"},
                {"alpha_projection",heads,"gdn.alpha"},
                {"beta_projection",heads,"gdn.beta.raw"}});
            group=pre;
            raw=ids[0];gate=ids[1];alpha_id=ids[2];beta_id=ids[3];
        }else{
            add(Op::Norm,h,1,Scalar::F32,{residual,g},{nx});
            auto project=[&](Storage &w,Storage &tmp,int rows,const char *name,const char *y){
                int weight=constant(w,size_t(h)*rows,name,Scalar::F16);
                int id=scratch(tmp,rows,y);
                add(Op::Gemv,h,rows,Scalar::F16,{weight,nx},{id});
                return id;
            };
            raw=project(wqkv,qkv,channels,"qkv_projection","gdn.qkv");
            gate=project(wz,z,width,"gate_projection","gdn.z");
            alpha_id=project(wa,alpha,heads,"alpha_projection","gdn.alpha");
            beta_id=project(wb,pre_beta,heads,"beta_projection","gdn.beta.raw");
        }
        history.reserve(d,3ull*channels*4);
        check(cudaMemsetAsync(history.p,0,history.bytes,stream));
        if(a.direct_front()){
            int previous=p.buffer(d,history.bytes,history.p,Dynamic::History,"gdn.history.front",true);
            Key key;key.cc=cc;key.op=Op::DeltaFront;key.align=16;key.weights=Scalar::F32;
            key.columns=key.ld=128;key.rows=heads;key.semantics=a.keys;
            if(team.reply_view>=0){
                key.layout=Layout::MappedPacket;
                row_cut=team.here;
                p.add(pre,key,db.bind(key),{previous,team.local_rows,shape,team.reply_view,bias,ca},
                      {previous,q,k,v,decay,beta,gate},-1,team.reply_writers);
            }else p.add(pre,key,db.bind(key),{previous,raw,shape,alpha_id,beta_id,bias,ca},
                       {previous,q,k,v,decay,beta});
        }else{
            add(Op::DeltaGates,heads,1,Scalar::F32,{alpha_id,beta_id,bias,ca},{decay,beta});
            int previous=p.buffer(d,history.bytes,history.p,Dynamic::History,"gdn.history",true);
            int convolved=scratch(conv,channels,"gdn.convolution");
            add(Op::Conv4,4,channels,Scalar::F32,{previous,raw,shape},{previous,convolved});
            add(Op::DeltaSplit,128,channels/128,Scalar::F32,{convolved},{q,k,v});
        }
        end=int(p.ops.size());
    }
    int apply(Program &p,int d,int cc,const Registry &db,int y){
        Key a;a.cc=cc;a.op=Op::DeltaNormGate;a.columns=a.ld=128;a.rows=spec.heads;a.align=16;a.weights=Scalar::F32;
        gated.reserve(d,spec.width()*4ull);
        int out=p.buffer(d,gated.bytes,gated.p,Dynamic::Token,"gdn.gated");
        p.add(group,a,db.bind(a),{y,scale,gate},{out});
        return out;
    }
    bool issue(const Node &node,const Program &p,cudaStream_t s)const{
        if(group<0 || node.segment>group)return false;
        int index=int(&node-p.ops.data());
        if((index<first || index>=end) && node.key.op!=Op::DeltaNormGate)return false;
        auto ptr=[&](int id){return static_cast<float*>(p.buffers.at(id).address);};
        const auto &in=node.input,&out=node.output;
        auto input=[&](int i){return ptr(in.at(i));};
        auto result=[&](int i){return ptr(out.at(i));};
        switch(node.key.op){
            case Op::Norm:normalize(input(0),input(1),result(0),node.key.columns,spec.eps,s,node.chosen.impl==Kernel::RmsPage?result(1):nullptr);break;
            case Op::Gemv:gemv(node.key,node.chosen,static_cast<const half*>(p.buffers.at(in[0]).address),
                               input(1),result(0),s);break;
            case Op::DeltaFront:
                if(node.chosen.impl==Kernel::DeltaPage){
                    text::advance_page<<<spec.channels()/128+div_up(spec.width(),256),256,0,s>>>(
                        result(0),input(1),reinterpret_cast<const float4*>(input(2)),input(3),input(4),input(5),
                        result(1),result(2),result(3),result(4),result(5),result(6),spec.eps,spec.keys,spec.heads,row_cut);
                    break;
                }
                text::advance_heads<<<spec.channels()/128+div_up(spec.heads,256),256,0,s>>>(
                    result(0),input(1),reinterpret_cast<const float4*>(input(2)),input(3),input(4),input(5),input(6),
                    result(1),result(2),result(3),result(4),result(5),spec.eps,spec.keys,spec.heads);break;
            case Op::DeltaGates:text::gdn_coefficients<<<div_up(spec.heads,32),32,0,s>>>(input(0),input(1),input(2),input(3),result(0),result(1),spec.heads);break;
            case Op::Conv4:kernels::history4<<<spec.channels()/128,128,0,s>>>(result(0),input(1),reinterpret_cast<const float4*>(input(2)),result(1),spec.channels());break;
            case Op::DeltaSplit:text::gdn_l2<<<spec.channels()/128,256,0,s>>>(input(0),result(0),result(1),result(2),spec.eps,spec.keys);break;
            case Op::DeltaNormGate:text::gdn_norm_gate<<<spec.heads,256,0,s>>>(input(0),input(1),input(2),result(0),spec.eps);break;
            default:throw std::logic_error("unsupported GDN projection");
        }
        check(cudaPeekAtLastError());
        return true;
    }
};
} // namespace p60
