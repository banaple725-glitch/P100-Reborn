#pragma once
#include "p60_registry.hpp"
#include <climits>
// Sequence semantics and physical row extents can be compiled on a host
// that has no CUDA context. Actual plane storage belongs to the backend.
namespace p60 {
// Absolute positions advance over the configured context. Only a layer
// which declares a local window may recycle physical rows. The optional
// index plane is part of sparse attention history, not an expert cache.
struct CacheLayout {
    int capacity=0,window=0;
    size_t key_width=0,value_width=0,index_bytes=0;
    int slots()const{return window?std::min(capacity,window):capacity;}
    // Sum of visible KV positions for causal dense attention. Full
    // layers grow triangularly. Sliding layers plateau at their own
    // physical slot count. No sparse-index density is inferred here.
    uint64_t dense_pairs(int rows)const{
        require(rows>=0 && rows<=capacity && window>=0,"prefix rows outside KV history");
        const uint64_t ramp=std::min(rows,slots());
        return ramp*(ramp+1)/2+(uint64_t(rows)-ramp)*ramp;
    }
    size_t key_row()const{return 2*key_width;}
    size_t value_row()const{return 2*value_width;}
    size_t row_bytes()const{return key_row()+value_row()+index_bytes;}
    size_t bytes()const{
        require(capacity>0 && window>=0 && key_width && value_width &&
                std::max({key_width,value_width,index_bytes})<=SIZE_MAX/6 &&
                row_bytes()<=SIZE_MAX/slots(),"KV allocation dimensions");
        return slots()*row_bytes();
    }
    int previous(int position)const{
        require(position>=0 && position<capacity,"KV position outside context");
        return window?std::min(position,slots()-1):position;
    }
    size_t live_bytes(int positions)const{
        require(positions>=0 && positions<=capacity,"invalid live KV range");
        return size_t(std::min(positions,slots()))*row_bytes();
    }
    static CacheLayout dense(int capacity,int groups,int dim,int window=0){
        require(groups>0 && dim>0,"invalid KV head partition");
        const size_t width=size_t(groups)*dim;
        return {capacity,window,width,width,0};
    }
};
// Q,K after the adapter's RoPE, K/V in [context, kv heads, dimension] FP16 layout.
// The caller supplies one causal position and the current valid length. Other masks,
// QSA selection and MLA compression are never inferred from a GQA geometry.
struct MixerSpec {
    Attention type;
    int heads,kv_heads,dim,length;
    float scale;
    int window=0;
    bool attention_sinks=false;
    static Attention dense_kind(int q,int kv){
        return q==kv?Attention::MHA:kv==1?Attention::MQA:Attention::GQA;
    }
    bool recurrent()const{return type==Attention::GDN;}
    int sharing()const{return heads/kv_heads;}
    int query_row(int group)const{return group*sharing()*dim;}
    int kv_row(int group)const{return group*dim;}
    MixerSpec partition(int groups)const{
        require(groups>0 && groups<=kv_heads && type!=Attention::QSA && !recurrent(),
                "invalid dense attention group partition");
        const int q=groups*sharing();
        return {dense_kind(q,groups),q,groups,dim,length,scale,window,attention_sinks};
    }
    void validate()const{
        require(heads>0 && kv_heads>0 && heads%kv_heads==0 && dim>0 && dim<=256 &&
                heads<=INT_MAX/dim && length>0 && std::isfinite(scale) && scale>0,"attention shape");
        bool legal=(type==Attention::MHA && heads==kv_heads) ||
                   (type==Attention::GQA && heads>kv_heads && kv_heads>1) ||
                   (type==Attention::MQA && heads>1 && kv_heads==1) ||
                   (type==Attention::QSA && heads==16 && kv_heads==2 && dim==256) ||
                   (type==Attention::GDN && dim==128 && heads<=65535);
        require(legal && window>=0 && ((!window && !attention_sinks) || (!recurrent() && type!=Attention::QSA)),
                "unsupported attention geometry");
    }
    Key shape(int cc=60)const{
        validate();Key a;a.cc=cc;
        a.op=type==Attention::GDN?Op::Recur:Op::Attention;
        a.columns=a.ld=dim;a.rows=heads;a.align=16;
        a.layout=type==Attention::GDN?Layout::StateF32:Layout::Fp16KV;
        a.semantics=type==Attention::GDN?1:unsigned(type);
        if(type==Attention::QSA){
            a.layout=Layout::SparseFour;a.semantics=4;
            a.sum=Sum::OrderedF32;a.weights=a.input=a.output=Scalar::F32;
        }
        if(type==Attention::GDN && (kv_heads!=16 || heads!=32))
            a.semantics|=unsigned(kv_heads)<<8;
        return a;
    }
    CacheLayout history()const{
        require(type!=Attention::GDN,"recurrent state has no K/V planes");
        auto binding=CacheLayout::dense(length,kv_heads,dim,window);
        if(type==Attention::QSA)binding.index_bytes=512;
        return binding;
    }
    size_t workspace()const{
        validate();
        require(type!=Attention::QSA,"indexed workspace depends on the active row plan");
        return type==Attention::GDN?0:size_t(length)*heads*4;
    }
};
} // p60
