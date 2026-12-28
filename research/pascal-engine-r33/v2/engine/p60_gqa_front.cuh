#pragma once
#include "p60_attention.cuh"
#include "p60_projection_pack.cuh"
namespace p60 {
// Text positions coincide in the three RoPE sections. Interleaved Q and gate
// occupy successive D-wide spans within each query head. No multimodal inputs.
struct TextAttention {
    int dim=0,heads=0,kv_heads=0,rotary=0,capacity=0;
    float base=0,eps=0,scale=0;
    bool gated=true;
    Attention pattern()const{
        return MixerSpec::dense_kind(heads,kv_heads);
    }
    const char *kind()const{return heads==kv_heads?"MHA":kv_heads==1?"MQA":"GQA";}
    int query_extent()const{return (gated?2:1)*heads*dim;}
    static TextAttention parse(const std::string &line){
        std::istringstream read(line);TextAttention a;
        require(bool(read>>a.dim>>a.heads>>a.kv_heads>>a.rotary>>a.capacity>>a.base>>a.eps>>a.scale),
                "text GQA geometry");
        std::string extra;
        if(read>>extra){
            require(extra=="plain" && !(read>>extra),"unknown query layout");
            a.gated=false;
        }
        require(a.rotary>0 && !(a.rotary%2) && a.rotary<=a.dim &&
                a.base>1 && std::isfinite(a.base) && a.eps>0 && std::isfinite(a.eps),"text GQA parameters");
        a.mixer().validate();
        require(a.heads<=65535 && a.heads*a.dim<=INT_MAX/2 && a.capacity<=INT_MAX-256,"text GQA capacity");
        return a;
    }
    MixerSpec mixer()const{return {pattern(),heads,kv_heads,dim,capacity,scale};}
    uint64_t resident_bytes(int h)const{
        const uint64_t q=uint64_t(dim)*heads,k=uint64_t(dim)*kv_heads;
        return 2*((gated?3:2)*q+2*k)*h+4*((q+k+2*h)+2*dim+(gated?4:2)*q+2*k+6*h+1)
              +mixer().history().bytes()+mixer().workspace();
    }
};
namespace text {
// Match the generic FP32 RMS tree. The unrotated suffix is copied exactly.
template<bool Cache=false>static __global__ void qk(TextAttention shape,const int *cursor,const float *in,
                           const float *weight,float *dest,bool query,
                           const float *vrow=nullptr,half *keys=nullptr,half *values=nullptr){
    const int i=threadIdx.x,d=shape.dim,head=blockIdx.x;
    const float *src=in+head*d*(query && shape.gated?2:1);
    __shared__ float tmp[8],row[256];
    const float v=i<d?src[i]:0.f;
    float v2=__fmaf_rn(v,v,0.f);
    const float scale=1.f/sqrtf(kernels::block_value<false>(v2,tmp)/d+shape.eps);
    if(i<d)row[i]=__fmul_rn(__fmul_rn(v,scale),weight[i]);
    __syncthreads();
    if(i>=d)return;
    size_t slot=0;
    if constexpr(Cache){
        slot=(size_t(*cursor)*shape.kv_heads+head)*d;
        values[slot+i]=__float2half_rn(vrow[head*d+i]);
    }
    const int split=shape.rotary/2;
    if(i<split){
        const float theta=float(*cursor)*powf(shape.base,-2.f*i/shape.rotary);
        float si,co;sincosf(theta,&si,&co);
        const float x=row[i],y=row[i+split];
        const float a=x*co-y*si,b=x*si+y*co;
        dest[head*d+i]=a;dest[head*d+i+split]=b;
        if constexpr(Cache){
            keys[slot+i]=__float2half_rn(a);
            keys[slot+i+split]=__float2half_rn(b);
        }
    }else if(i>=shape.rotary){
        dest[head*d+i]=row[i];
        if constexpr(Cache)keys[slot+i]=__float2half_rn(row[i]);
    }
}
static __global__ void apply_gate(int d,int width,const float *q_gate,const float *mix,float *out){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j<width){
        float g=q_gate[(2*(j/d)+1)*d+j%d];
        out[j]=__fmul_rn(mix[j],1.f/(1.f+expf(-g)));
    }
}
} // namespace text

struct GqaFront {
    TextAttention shape;
    int group=-1,base_index=-1,limit=0;
    Storage gamma,q_scale,k_scale,wq,wk,wv,norm,q_full,k_raw,gated;
    int gate_source=-1,cache_input=-1,cache_scale=-1;
    void prepare(Program &p,const Registry &db,text::RowTeam &team,int &pre,int d,int cc,int h,const TextAttention &spec,
                 FileBank &file,int cursor,int input,int q,int k,int v,Storage *joined=nullptr){
        shape=spec;group=pre;base_index=int(p.ops.size());
        auto bind=[&](Storage &buffer,size_t bytes,const char *name){
            buffer.reserve(d,bytes);
            return p.buffer(d,bytes,buffer.p,Dynamic::Token,name);
        };
        auto constant=[&](Storage &buffer,size_t count,const char *name,Scalar t){
            const size_t bytes=count*LayerSpec::item(t);
            buffer.reserve(d,bytes);
            file.put_tensor(name,t,buffer);
            return p.buffer(d,bytes,buffer.p,Dynamic::None,name,true);
        };
        const int a=constant(gamma,h,"norm_before",Scalar::F32);
        const int qs=constant(q_scale,spec.dim,"query_norm",Scalar::F32);
        const int ks=constant(k_scale,spec.dim,"key_norm",Scalar::F32);
        const int width=spec.dim*spec.heads,kv=spec.dim*spec.kv_heads;
        const int nq=spec.query_extent();
        const char *qrole=spec.gated?"query_gate":"query_projection";
        const char *qname=spec.gated?"query_with_gate":"query_projection";
        const int nx=bind(norm,4ull*h,"norm_before.y");
        int raw;
        auto add=[&](Op op,int n,int rows,Scalar t,std::vector<int> from,int target,unsigned mode=0){
            Key a;a.cc=cc;a.op=op;a.columns=a.ld=n;a.rows=rows;a.align=16;a.weights=t;a.semantics=mode;
            p.add(pre,a,db.bind(a),from,{target});
        };
        if(joined){
            auto ids=text::stacked_projection(p,db,team,pre,d,cc,h,file,input,a,nx,wq,*joined,"projection.stack.gqa",{
                {"value_projection",kv,"value",v},
                {qrole,nq,qname},
                {"key_projection",kv,"key.before_rotation"}});
            group=pre;
            gate_source=ids[1];raw=ids[2];
        }else{
            add(Op::Norm,h,1,Scalar::F32,{input,a},nx);
            const int qmat=constant(wq,size_t(nq)*h,qrole,Scalar::F16);
            const int kmat=constant(wk,1ull*kv*h,"key_projection",Scalar::F16);
            const int vmat=constant(wv,1ull*kv*h,"value_projection",Scalar::F16);
            gate_source=bind(q_full,4ull*nq,qname);
            raw=bind(k_raw,4ull*kv,"key.before_rotation");
            add(Op::Gemv,h,nq,Scalar::F16,{qmat,nx},gate_source);
            add(Op::Gemv,h,kv,Scalar::F16,{kmat,nx},raw);
            add(Op::Gemv,h,kv,Scalar::F16,{vmat,nx},v);
        }
        add(Op::HeadNormRotary,spec.dim,spec.heads,Scalar::F32,{gate_source,qs,cursor},q,1);
        if(std::getenv("P60_ROTARY_CACHE")){
            cache_input=raw;cache_scale=ks;
        }else add(Op::HeadNormRotary,spec.dim,spec.kv_heads,Scalar::F32,{raw,ks,cursor},k,0);
        limit=int(p.ops.size());
    }
    int apply(Program &p,int d,int cc,const Registry &db,int y){
        if(!shape.gated)return y;
        Key a;a.cc=cc;a.op=Op::SigmoidGate;a.columns=a.ld=shape.dim;a.rows=shape.heads;a.align=16;a.weights=Scalar::F32;
        gated.reserve(d,4ull*shape.heads*shape.dim);
        int id=p.buffer(d,gated.bytes,gated.p,Dynamic::Token,"gqa.gated");
        p.add(group,a,db.bind(a),{gate_source,y},{id});
        return id;
    }
    bool issue(const Node &node,const Program &p,cudaStream_t stream)const{
        if(group<0 || node.segment>group)return false;
        const int i=int(&node-p.ops.data())-base_index;
        if((i<0 || i+base_index>=limit) && node.key.op!=Op::SigmoidGate)return false;
        auto ptr=[&](int id){return static_cast<float*>(p.buffers.at(id).address);};
        const auto &in=node.input;
        float *result=ptr(node.output.at(0));
        switch(node.key.op){
            case Op::Norm:normalize(ptr(in[0]),ptr(in[1]),result,node.key.columns,shape.eps,stream,node.chosen.impl==Kernel::RmsPage?ptr(node.output.at(1)):nullptr);break;
            case Op::Gemv:gemv(node.key,node.chosen,static_cast<const half*>(p.buffers.at(in[0]).address),
                               ptr(in[1]),result,stream);break;
            case Op::HeadNormRotary:
                text::qk<false><<<node.key.rows,256,0,stream>>>(shape,static_cast<const int*>(p.buffers.at(in[2]).address),
                           ptr(in[0]),ptr(in[1]),result,node.key.semantics!=0);
                break;
            case Op::SigmoidGate:{
                const int width=shape.heads*shape.dim;
                text::apply_gate<<<div_up(width,128),128,0,stream>>>(shape.dim,width,ptr(in[0]),ptr(in[1]),result);
                break;}
            default:throw std::logic_error("unbound input projection");
        }
        check(cudaPeekAtLastError());
        return true;
    }
};
} // namespace p60
