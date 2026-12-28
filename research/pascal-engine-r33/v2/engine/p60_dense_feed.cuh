#pragma once
#include "p60_expert_backend.cuh"
#include "p60_linear.cuh"
#include "p60_schedule.cuh"
namespace p60 { namespace dense {
// A resident, non-routed FFN. The same projection keys also describe
// the shared branch of a routed layer. Gated storage is gate/up/down,
// ordinary storage is up/down. The optional sigmoid is a separate op.
struct FixedFeed {
    FeedSpec spec;
    Key first,last;
    static FixedFeed compile(FeedSpec f,int cc,int owner,bool legacy=false){
        require(!f.routed(),"routed FFN requires the expert planner");
        const bool gated=f.kind==FeedKind::Gated;
        const auto &m=f.matrix;
        const int h=m.hidden,i=m.intermediate;
        auto make=[&](Op op,int cols,int rows){
            Key key;
            key.cc=cc;key.binding_device=owner;
            key.activation=m.activation;
            key.columns=key.ld=cols;key.rows=rows;key.align=16;
            key.op=op;key.k=key.experts=1;
            return key;
        };
        auto up=make(gated?Op::Shared:Op::Gemv,h,i);
        auto down=make(gated?Op::Down:Op::Gemv,i,h);
        if(legacy){
            require(gated && m.activation==Act::Silu,"legacy gate activation");
            up.sum=Sum::LegacyGateF32;down.sum=Sum::SharedTree;
        }
        return {f,up,down};
    }
    static FixedFeed shared(const LayerSpec &m,int cc,int owner){
        return compile(FeedSpec::dense(m.hidden,m.shared_width,m.activation,true,WeightEncoding::F16),
                       cc,owner,m.native_branches);
    }
    int lower(Program &p,int seg,const Registry &db,int weights,int x,int mid,int y,bool joined=false,
              int output_weights=-1,bool split=false)const{
        const int h=spec.matrix.hidden,w=spec.matrix.intermediate;
        const int d=p.segments.at(seg).device;
        auto check_input=[&](int i,size_t bytes){
            const auto &b=p.buffers.at(i);
            require(b.device==d && b.bytes>=bytes,"resident FFN extent");
        };
        check_input(x,4ull*h);check_input(mid,4ull*w);check_input(y,4ull*h);
        if(spec.kind==FeedKind::Gated){
            check_input(weights,spec.resident_matrices());
            if(!joined)p.add(seg,first,db.bind(first),{weights,x},{mid});
            if(split)seg=p.segment(d);
            return p.add(seg,last,db.bind(last),{weights,mid},{y});
        }
        require(!joined && output_weights>=0,"ungated FFN binding");
        check_input(weights,2ull*w*h);check_input(output_weights,2ull*w*h);
        Linear::bind(p,first,{weights,x,mid}).add(p,seg,db);
        auto a=first;
        a.op=Op::Activation;a.weights=Scalar::F32;
        a.columns=a.ld=w;a.rows=1;
        p.add(seg,a,db.bind(a),{mid},{mid});
        if(split)seg=p.segment(d);
        return Linear::bind(p,last,{output_weights,mid,y}).add(p,seg,db);
    }
    void issue(const Program &p,const Node &n,cudaStream_t stream)const{
        if(n.key.op==Op::Gemv){Linear::issue(p,n,stream);return;}
        if(n.key.op==Op::Activation){
            auto *input=static_cast<const float*>(p.buffers.at(n.input[0]).address);
            auto *output=static_cast<float*>(p.buffers.at(n.output[0]).address);
            activation(input,output,n.key.columns,n.key.activation,stream);
            return;
        }
        require(n.key.op==Op::Shared || n.key.op==Op::Down,"invalid dense FFN node");
        moe::BoundExpert::bind(p,spec.matrix,n.key,n.device,-1,n.input,n.output).run(n.chosen,stream);
    }
};
}} // p60::dense
