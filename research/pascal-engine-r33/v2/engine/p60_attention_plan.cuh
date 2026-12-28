#pragma once
#include "p60_attention.cuh"
namespace p60 { namespace attention {
// Full and rolling causal histories share the same [group,position,dim]
// FP16 storage. Sinks are per query head and participate once, at merge.
// Full and sliding layers share a scratch arena, never their KV history.
struct Partitions {
    int full,sliding;
    int count(bool window)const{return window?sliding:full;}
    static size_t scratch(int heads,int dim,int parts){
        return sizeof(float)*size_t(heads)*(dim+2)*parts;
    }
    size_t bytes(int heads,int dim)const{return scratch(heads,dim,std::max(full,sliding));}
    static Partitions choose(int capacity,int window,int full_hint,int window_hint){
        auto select=[](int n,int hint){
            int parts=hint?hint:std::max(1,std::min(64,(n+255)/256));
            require(parts>=1 && parts<=max_history_parts,"history split extent");
            return parts;
        };
        return {select(capacity,full_hint),select(std::min(capacity,window),window_hint)};
    }
};
struct Window {
    MixerSpec mixer;
    int window,capacity,parts,cohort=0;
    bool tree=false;
    int rows=1,update=0;
    bool lanes=false;
    void validate()const{
        mixer.validate();
        require(!lanes || (tree && !window && (parts==64 || parts==128 || parts==224 || parts==256)),
                "warp metadata merge requires a fixed full-history tree");
        require(!update || (update==3 && !window && (cohort==2 || cohort==4 || cohort==8) && rows==2) ||
                ((update==1 || update==2) && !window && cohort==2 && (rows==2 || rows==4)),
                "online attention accumulation mode");
        require(cohort==0 || ((cohort==1 || cohort==2 || cohort==4 || (cohort==8 && update==3)) &&
             (mixer.heads/mixer.kv_heads)%cohort==0),"KV sharing group");
        require(mixer.dim==64 && capacity>0 && window>=0 && parts>=1 && parts<=max_history_parts &&
          mixer.length==capacity && (window==0 || capacity<=window),"windowed GQA shape");
    }
    Key key(int cc)const{
        validate();
        auto k=mixer.shape(cc);
        // The previously unused code 3 denotes eight queries. Preserve
        // bit 4 for the separate tree-merge choice and all prior keys.
        const unsigned group_code=cohort==8?3:unsigned(cohort);
        k.layout=Layout::SinkKV;k.semantics=(window?1u:0u)|(group_code<<1)|(tree?16:0)|(unsigned(rows-1)<<5)|(lanes?128u:0u)|(unsigned(parts)<<8)|(unsigned(update)<<17);
        return k;
    }
};

// Compile one layout before estimating memory or issuing the prompt.
// The KV writer, the online reductions, and the scratch planner all use it.
struct HistoryPolicy {
    Partitions parts{};
    int full=0,sliding=0,rows=1,update=0;
    bool tree=false,specialized=false,lanes=false;
    struct Options {
        int width,rolling,rows,update,parts,local;
        bool tree,automatic,lanes;
    };
    static HistoryPolicy compile(Options hints,int capacity,int prompt,int limit,
                                 int dimension,int sharing,int groups,bool sm60){
        require(prompt>0 && prompt<=capacity && groups>0,"invalid causal history");
        const bool cohort=hints.automatic && sm60 && dimension==64 && sharing==8 &&
                          groups==1 && prompt>=32768;
        if(cohort){
            hints.width=4;hints.rows=2;hints.update=3;hints.parts=224;
            if(hints.rolling<0)hints.rolling=4;
        }
        if(hints.rolling<0)hints.rolling=std::min(4,hints.width);
        return {Partitions::choose(capacity,limit,hints.parts,hints.local),hints.width,
            hints.rolling,hints.rows,hints.update,hints.tree,cohort,hints.lanes};
    }
    Window bind(MixerSpec mixer)const{
        const int limit=mixer.window;
        mixer.length=mixer.history().slots();
        Window out{mixer,limit,mixer.length,parts.count(limit!=0)};
        out.cohort=limit?sliding:full;
        out.tree=tree;
        if(!limit){out.rows=rows;out.update=update;out.lanes=lanes;}
        out.validate();
        return out;
    }
};

// One scored index row covers four positions. If the whole request fits
// the selection width the rank grid and its storage are both unnecessary.
struct IndexPlan {
    bool full;
    int columns,parts,blocks;
    static IndexPlan choose(int capacity,int horizon){
        require(capacity>0 && capacity<=327680 && horizon>=0 && horizon<=capacity,"indexed span");
        const int n=horizon?horizon:capacity;
        const bool all=n/4<=512;
        const int cols=all?std::max(16,((n+63)/64)*16):std::max(512,((n+255)/256)*64);
        const int used=(cols+1279)/1280;
        require(used<=64,"rank grid exceeds capacity");
        return {all,cols,all?(n+255)/256:9,all?0:(used>=52 && used<=56?used:64)};
    }
};
struct Selection {
    int projection,key_norm,query_norm,pick,scores,rows,mask,limit,gated;
    std::vector<int> mapped;
    std::vector<int> sources()const{
        if(!mapped.empty())return mapped;
        require(projection>=0,"missing QKV projection");
        return {projection};
    }
    void attach(Key &k)const{
        if(!mapped.empty()){
            k.semantics=6;
            k.shards=int(mapped.size());
        }
    }
};
struct Operands {
    int position,query,key,value,output,workspace;
    // In-place QKV is tracked as one allocation when a single projection
    // produces all three. A preceding K RMS and rotary can be folded when
    // the raw row and its scale are both available.
    int frequency=-1,sink=-1,raw=-1,norm=-1;
    const Selection *selection=nullptr;
};
struct Step {
    Key key;
    Choice code;
    std::vector<int> in,out;
};

// Compile the live K,V write and its consumer from a causal attention
// specification. Shape, precision and layout determine the valid writers.
// The model declares operands. Only the backend emits CUDA work.
template<class Emit>
inline void lower(Program &program,const Registry &db,int cc,
                  const Window &w,const ResidentKV &kv,const Operands &ids,Emit emit){
    const auto &m=w.mixer;
    const auto &layout=kv.layout;
    const bool indexed=ids.selection!=nullptr;
    const bool sinks=ids.sink>=0;
    const bool normalize=ids.raw>=0;
    const size_t width=size_t(m.kv_heads)*m.dim;
    m.validate();
    require(m.type!=Attention::GDN && m.length==layout.slots() &&
            layout.key_width==width && layout.value_width==width &&
            indexed==(m.type==Attention::QSA) && layout.index_bytes==(indexed?size_t(512):0) &&
            w.window==layout.window && w.capacity==layout.slots() &&
            kv.backing.bytes==layout.bytes(),"attention history layout");
    require(sinks==m.attention_sinks && (ids.norm>=0)==normalize && (ids.frequency>=0)==sinks &&
            !(normalize && sinks) && !(indexed && (normalize || sinks)) &&
            (sinks || !w.window),"attention writer semantics");
    const int k=kv.bind(program,kv.keys,"K"),v=kv.bind(program,kv.values,"V");
    auto mix=sinks?w.key(cc):m.shape(cc);
    auto put=mix;
    put.op=Op::KvAppend;put.output=Scalar::F16;
    put.rows=m.kv_heads;put.semantics=0;
    std::vector<int> input{ids.position},written{k,v},consume{ids.position,ids.query,k,v};
    if(indexed){
        const auto &s=*ids.selection;
        require(w.parts>=1 && w.parts<=9 && program.buffers.at(ids.workspace).bytes>=
                    sizeof(float)*size_t(w.parts)*m.heads*m.dim &&
                program.buffers.at(ids.output).bytes>=sizeof(float)*2ull*w.parts*m.heads,
                "indexed attention workspace");
        // This writer rotates and appends FP16 K/V while generating FP32 Q
        // and the selected active row window. Mixed outputs stay distinct.
        put.rows=m.heads+m.kv_heads;put.output=Scalar::F32;
        put.semantics=4;s.attach(put);
        mix.ld=mix.columns=w.parts*m.dim;
        input=s.sources();
        input.insert(input.end(),{s.key_norm,s.query_norm});
        if(s.pick>=0)input.push_back(s.pick);
        input.insert(input.end(),{s.scores,ids.position});
        written={s.rows,s.mask,s.limit,k,v,ids.query};
        consume={ids.query,k,v,s.rows,s.mask,s.limit};
    }else if(sinks){
        require(program.buffers.at(ids.workspace).bytes>=Partitions::scratch(m.heads,m.dim,w.parts),
                "small attention partition arena");
        require(ids.key==ids.query && ids.value==ids.query,"rotary requires a joint projection");
        put.rows=m.heads+m.kv_heads;put.semantics=1u+(w.cohort!=0);
        input.insert(input.end(),{ids.query,ids.frequency});
        written.push_back(ids.query);
        consume.push_back(ids.sink);
    }else if(normalize){
        put.weights=Scalar::F32;put.semantics=1;
        input.insert(input.end(),{ids.raw,ids.norm,ids.value});
        written.push_back(ids.key);
    }else{
        input.insert(input.end(),{ids.key,ids.value});
    }
    const auto writer=db.bind(put),reader=db.bind(mix);
    require(writer.impl!=Kernel::Unsupported && reader.impl!=Kernel::Unsupported,"unsupported causal attention");
    emit(Step{put,writer,std::move(input),std::move(written)});
    emit(Step{mix,reader,std::move(consume),{ids.workspace,ids.output}});
    if(indexed){
        auto gate=m.shape(cc);
        gate.op=Op::SigmoidGate;gate.output=Scalar::F16;ids.selection->attach(gate);
        auto in=ids.selection->sources();
        in.insert(in.begin(),{ids.workspace,ids.output});in.push_back(ids.position);
        auto code=db.bind(gate);
        require(code.impl!=Kernel::Unsupported && ids.selection->gated>=0,"indexed gate not bound");
        emit(Step{gate,code,std::move(in),{ids.selection->gated,ids.position}});
    }
}
}} // namespace p60::attention
