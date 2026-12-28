#pragma once
#include "p60_mixer.hpp"
#include "p60_feed.hpp"
#include <cstdlib>
namespace p60 {
// Per-position layer semantics. An input update changes the residual before
// the mixer (for example a token-dependent temporal convolution). History
// is an observable effect, even for a position with no requested logits.
struct BlockFlow {
    enum class Op { InputUpdate, History, Mix, Route, Expert, Shared, Reduce, Dense, Residual };
    struct Node {
        Op op;
        int layer;
        int input,side;
        bool effect;
    };
    struct Layer {
        int index;
        MixerSpec mixer;
        FeedSpec ffn;
        bool route=false,experts=false,shared=false,reduce=false,dense=false;
        bool input=false,history=false,mix=false,feed=false,link=false;
    };
    struct Schedule {
        std::vector<Layer> blocks;
        int kept=0,removed=0;
        const MixerSpec &at(int i)const{return blocks.at(i).mixer;}
        void dump(std::ostream &out,const char *phase)const{
            size_t full=0,rolling=0,delta=0,indexed=0,bytes=0;
            for(const auto &b:blocks)if(b.history){
                if(b.mixer.recurrent()){++delta;continue;}
                const auto kv=b.mixer.history();
                bytes+=kv.bytes();
                if(kv.index_bytes)++indexed;
                else if(kv.window)++rolling;
                else ++full;
            }
            out<<"sequence_layout "<<phase<<" full="<<full<<" rolling="<<rolling
               <<" indexed="<<indexed<<" recurrent="<<delta<<" kv_bytes="<<bytes<<"\n";
            size_t history=0,mix=0,feed=0,links=0,inputs=0,sinks=0;
            size_t routed=0,dense=0,shared=0,selected=0,mx=0;
            uint64_t active=0,resident=0;
            for(auto &b:blocks){
                sinks+=b.mix && b.mixer.attention_sinks;
                if(!b.feed)continue;
                routed+=b.route;dense+=b.dense;shared+=b.shared;
                selected+=b.route?b.ffn.selected():0;
                mx+=b.ffn.encoding==WeightEncoding::MXFP4;
                active+=b.ffn.active_matrices();resident+=b.ffn.resident_matrices();
            }
            out<<"layer_program "<<phase<<" routed="<<routed<<" dense="<<dense<<" shared="<<shared
               <<" selections="<<selected<<" sinks="<<sinks<<" mxfp4="<<mx
               <<" logical_matrices="<<resident<<" active_matrices="<<active<<"\n";
            for(auto &b:blocks){
                history+=b.history;mix+=b.mix;feed+=b.feed;links+=b.link;inputs+=b.input;
            }
            out<<"block_flow "<<phase<<" kept="<<kept<<" removed="<<removed
               <<" updates="<<inputs<<" history="<<history<<" mixers="<<mix
               <<" feeds="<<feed<<" links="<<links<<"\n";
        }
    };
    std::vector<Node> ops;
    std::vector<Layer> layers;
    int result=-1;
    void add(MixerSpec mixer,FeedSpec ffn,bool update=false){
        mixer.validate();
        const bool separate_history=!mixer.recurrent();
        const int layer=int(layers.size());
        if(layer)require(layers.back().ffn.matrix.hidden==ffn.matrix.hidden,"residual widths");
        layers.push_back({layer,mixer,ffn});
        auto push=[&](Op op,int a,int b,bool side_effect){
            ops.push_back({op,layer,a,b,side_effect});
            return int(ops.size())-1;
        };
        const int residual=update?push(Op::InputUpdate,result,-1,true):result;
        // A fused state writer must retain its whole mixer if its state
        // is required. A detached KV projection need not run the query.
        const int write=push(Op::History,residual,-1,true);
        const int mixed=push(Op::Mix,residual,write,!separate_history);
        int branch;
        if(ffn.routed()){
            const int route=push(Op::Route,mixed,-1,false);
            const int expert=push(Op::Expert,mixed,route,false);
            const int shared=ffn.shared()?push(Op::Shared,mixed,-1,false):-1;
            branch=push(Op::Reduce,expert,shared,false);
        }else branch=push(Op::Dense,mixed,-1,false);
        result=push(Op::Residual,mixed,branch,false);
    }
    Schedule compile(bool output,bool join)const{
        if(result<0)throw std::invalid_argument("empty block program");
        Schedule plan;
        plan.blocks=layers;
        std::vector<unsigned char> live(ops.size());
        live[result]=output;
        for(int i=int(ops.size());i-->0;){
            const Node &n=ops[i];
            if(!n.effect && !live[i]){++plan.removed;continue;}
            ++plan.kept;
            if(n.input>=0)live[n.input]=1;
            if(n.side>=0)live[n.side]=1;
            auto &b=plan.blocks[n.layer];
            switch(n.op){
                case Op::InputUpdate:b.input=true;break;
                case Op::History:b.history=true;break;
                case Op::Mix:b.mix=true;break;
                case Op::Route:b.route=true;break;
                case Op::Expert:b.experts=true;break;
                case Op::Shared:b.shared=true;break;
                case Op::Reduce:b.reduce=true;break;
                case Op::Dense:b.dense=true;break;
                case Op::Residual:b.feed=true;break;
            }
        }
        for(const auto &b:plan.blocks){
            require(b.history && (!b.feed || b.mix) &&
                    b.route==b.experts && b.route==b.reduce && b.feed==(b.dense || b.route) &&
                    b.shared==(b.route && b.ffn.shared()),"broken FFN dependency");
        }
        for(size_t i=1;i<plan.blocks.size();++i){
            auto &a=plan.blocks[i-1];
            const auto &b=plan.blocks[i];
            a.link=join && a.feed && b.history && !b.input;
        }
        return plan;
    }
    static bool keep_output(){return std::getenv("P60_KEEP_PREFIX_OUTPUT")!=nullptr;}
};
} // namespace p60

