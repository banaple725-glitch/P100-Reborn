#pragma once
#include "p60_runtime.cuh"
#include "p60_prompt_experts.cuh"
#include "p60_routed.cuh"
#include "p60_rank_publish.cuh"
#include "p60_gate_grid.cuh"
#include "p60_staged_ops.cuh"

namespace p60 { namespace moe {
// The weighted sum can be folded into the down projection when a bank
// owns its reduction. A rank-ordered cross-device gather must retain rows.
struct Reduction {
    bool fused;
    size_t rows;
    static Reduction choose(const LayerSpec &m,Result result,bool requested){
        bool fold=requested && result!=Result::RankRows &&
                  m.activation==Act::ShiftedGLU && m.route.k==4;
        return {fold,fold?0:size_t(m.hidden)*m.route.k};
    }
};
struct Slice {
    int device,cc,shards,width;
    Result result;
    bool pair=false,merge=false,relay=false;
};
struct Operands {
    int gate,down,input,ranks,middle,rows;
    int gate_bias=-1,down_bias=-1,output=-1;
};
struct Step {
    Key key;
    std::vector<int> in;
    int out;
    bool merged=false;
};
struct PrefixProjection {
    int pair=0;
    static PrefixProjection lower(const LayerSpec &m,bool enable,bool local){
        if(local)enable=true;
        if(!enable)return {};
        require(m.activation==Act::ShiftedGLU && !m.packed_routed && !m.shared_width,
                "interleaved gate projection");
        return {local?2:1};
    }
    uint64_t temporary(uint64_t ranks,uint64_t width)const{return pair?0:2*ranks*width;}
};
// Independent shared and selected gate rows have one activation producer.
// Their reductions and output dtypes remain separate. An input phase
// changing either reduction can expand the node before capture.
struct GateGroup {
    struct Selected {
        const half *weights;
        const Rank *ranks;
        half *out;
        int device;
        __device__ __forceinline__ void issue(int part,unsigned row,const float2 *x)const{
            unsigned mask=kernels::rank_mask(ranks,device,8);
            if(part)mask&=mask-1;
            while(mask){
                int r=__ffs(mask)-1;
                const auto *g=weights+ranks[r].slot.byte_offset/sizeof(half);
                fast::gate_row_warp<2048,512,0>(reinterpret_cast<const unsigned*>(g+2048*512),
                    reinterpret_cast<const unsigned*>(g),x,out+512*r,0,row,Act::Silu,0.f);
                mask&=mask-1;
                mask&=mask-1;
            }
        }
    };
    static bool lower(Program &p,int seg,const Registry &reg,Key shared,int shards,
                      const LayerSpec &m,int fixed,int routed,int x,int ranks,int a,int b,int bank,int gate,int mask){
        auto *flag=std::getenv("P60_GATE_GRID");
        if(!flag || !m.native_branches || !m.packed_routed || m.intermediate!=m.shared_width ||
           lookup(shared).impl!=Kernel::SharedPairs)return false;
        auto key=shared;
        key.op=Op::SharedRouted;key.layout=Layout::InterleavedBank;
        key.experts=m.route.experts;key.k=m.route.k;key.shards=shards;
        key.output=Scalar::F16;key.semantics=std::atoi(flag);
        require(key.semantics==1 || key.semantics==2,"invalid gate layout");
        if(std::getenv("P60_SHARE_PACKET")){
            require(p.buffers.at(a).bytes>=6ull*m.shared_width,"missing shared projection packet");
            key.semantics|=8u;
        }
        const bool project=gate>=0;
        if(project){
            require(mask>=0 && m.shared_sigmoid && m.shared_gate==Scalar::F32 &&
                    p.buffers.at(gate).bytes==4ull*m.hidden && p.buffers.at(mask).bytes==4,
                    "shared projection storage");
            key.semantics|=4;
        }
        if(lookup(key).impl==Kernel::Unsupported)return false;
        std::vector<int> in{fixed,routed,x,ranks},out{a,b};
        if(project){in.push_back(gate);out.push_back(mask);}
        p.add(seg,key,reg.bind(key),std::move(in),std::move(out),bank);
        return true;
    }
    static void issue(int device,bool weave,const half2 *common,const half *routed,const float2 *x,
                      const Rank *ranks,float *fixed,half *rows,cudaStream_t st,fast::ScalarTile scalar,bool packet){
        fast::SharedRows a{common+2048*512/2,common,x,fixed,Act::Silu,0.f,packet?reinterpret_cast<half*>(fixed+512):nullptr};
        Selected b{routed,ranks,rows,device};
        if(scalar.weight){
            if(weave)fast::gate_grid<2,true,true><<<513,128,0,st>>>(a,b,scalar);
            else fast::gate_grid<2,false,true><<<513,128,0,st>>>(a,b,scalar);
        }else if(weave)fast::gate_grid<2,true><<<512,128,0,st>>>(a,b);
        else fast::gate_grid<2,false><<<512,128,0,st>>>(a,b);
    }
    static void expand(const Node &n,std::vector<Node> &nodes){
        if(n.key.op!=Op::SharedRouted){nodes.push_back(n);return;}
        auto a=n,b=n;
        a.key.op=Op::Shared;a.key.output=Scalar::F32;a.key.layout=Layout::Row;
        a.key.experts=a.key.k=a.key.shards=1;a.key.semantics=0;
        a.bank=-1;a.input={n.input[0],n.input[2]};a.output={n.output[0]};
        b.key.op=Op::GateUp;b.key.semantics=0;
        b.input={n.input[1],n.input[2],n.input[3]};b.output={n.output[1]};
        a.chosen=lookup(a.key);b.chosen=lookup(b.key);
        require(a.chosen.impl==Kernel::SharedPairs && b.chosen.impl==Kernel::BankGate,
                "unsupported gate decomposition");
        nodes.push_back(std::move(a));nodes.push_back(std::move(b));
        if(n.key.semantics&4u){
            // A prompt may select FP32 GEMM for this output. Restore the
            // original scalar projection before specializing the math.
            auto c=n;
            c.key.op=Op::Gemv;c.key.layout=Layout::Row;c.key.sum=Sum::Projection256F32;
            c.key.output=c.key.weights=Scalar::F32;c.key.rows=c.key.shards=1;
            c.key.binding_device=-1;c.key.semantics=0;c.bank=-1;
            c.input={n.input.at(4),n.input.at(2)};c.output={n.output.at(2)};
            c.chosen=lookup(c.key);
            require(c.chosen.impl==Kernel::Logit256,"unsupported scalar decomposition");
            nodes.push_back(std::move(c));
        }
    }
};
struct Router {
    Key key;
    Choice code;
    RouteSpec spec;
    static Router compile(const LayerSpec &m,int cc,int shards,bool warp=false,bool relay=false){
        auto k=m.key(Op::Route,m.route.experts,m.route.k,shards);
        k.cc=cc;k.weights=Scalar::F32;
        auto code=route_kernel(m.route,cc,1,k.align,m.packed_routed);
        require(code.impl!=Kernel::Unsupported,"unsupported routing policy");
        if(code.impl==Kernel::Route256 && std::getenv("P60_RANK_TILES")){
            code={Kernel::RankTile256,128,sizeof(fast::LiveRanks)};
            k.semantics|=1u<<12;
        }
        if(warp && kernels::small_raw(m.route)){
            code={relay?Kernel::HostBridge:Kernel::RankWarp32,32,0};
            k.semantics|=1u<<10;
        }
        if(relay){
            require(code.impl==Kernel::HostBridge,"rank publication requires a mapped selector");
            k.semantics|=1u<<11;
        }
        return {k,code,m.route};
    }
    bool publish(int device,int hidden){
        if(code.impl!=Kernel::Route256 || hidden%4 || !spec.native())return false;
        auto target=key;
        target.layout=Layout::MappedPacket;target.binding_device=device;
        Choice fused=match_shape(target);
        if(fused.impl!=Kernel::RankPublish)return false;
        if(std::getenv("P60_EARLY_BOUND"))fused.impl=Kernel::RankBound;
        key=target;code=fused;
        code.scratch=sizeof(fast::LiveRanks)+8*sizeof(Rank);
        return true;
    }
    bool bind(const Registry &registry,int device){
        // Only compare interchangeable selectors. A fused page publisher
        // and a local descriptor have different output contracts.
        if(code.impl!=Kernel::Route256)return false;
        key.binding_device=device;
        require(spec.native() && key.ordered_router(),"unknown router layout");
        if(!registry.measured(key))return false;
        code=registry.bind(key);
        if(code.impl==Kernel::RankTile256 || code.impl==Kernel::RankPair256)code.scratch=sizeof(fast::LiveRanks);
        return true;
    }
    static void launch(Choice kernel,const RouteSpec &policy,const float *score,const float *correction,
                       const Slot *map,Rank *out,cudaStream_t stream,Rank *page=nullptr,int tokens=1){
        if(kernel.impl==Kernel::RankTile256 || kernel.impl==Kernel::RankPair256){
            require(tokens==1 && policy.native(),"rank tiles require the native 256-way score");
            bank::OrderedRequest r={score,{out},{out,map},policy.clamp,policy.scale,policy.denominator_bias};
            if(kernel.impl==Kernel::RankPair256)bank::ranked_tile<true><<<1,32,0,stream>>>(r);
            else bank::ranked_tile<false><<<1,128,0,stream>>>(r);
        }else if(kernel.impl==Kernel::Route256){
            if(tokens==1)bank::run_route(score,out,map,policy,stream);
            else bank::ordered_routes<<<tokens,32,0,stream>>>(score,out,map,policy.clamp,policy.scale,policy.denominator_bias);
        }else if(kernel.impl==Kernel::RankWarp32 || kernel.impl==Kernel::HostBridge){
            kernels::top4_warp<<<tokens,32,0,stream>>>(score,map,out,page);
        }else if(tokens==1){
            kernels::route<<<1,256,0,stream>>>(score,correction,policy,map,out);
        }else{
            kernels::route_many<<<tokens,256,0,stream>>>(score,correction,policy,map,out);
        }
    }
    void issue(const float *score,const Slot *map,Rank *out,cudaStream_t st,Rank *page=nullptr,int n=1)const{
        launch(code,spec,score,nullptr,map,out,st,page,n);
    }
};

// Emits the operations and true intermediate dependencies before capture.
// Physical buffers and calibrated kernel bindings remain owned by the
// executor. The sink is invoked only at load time.
template<class Emit>
inline void lower(const LayerSpec &m,Slice part,const Operands &v,Emit emit){
    const bool rows=part.result==Result::RankRows;
    const bool sliced=part.result==Result::ChannelSum;
    const bool biased=m.activation==Act::ShiftedGLU;
    require(part.width>0 && part.width<=m.intermediate && (sliced || part.width==m.intermediate) &&
            part.device>=0 && pascal_cc(part.cc) && part.shards>0,"invalid expert partition");
    require(biased==(v.gate_bias>=0) && (biased || v.down_bias<0) &&
            (rows || v.output>=0) && (!rows || (!part.pair && !part.merge && !biased)),
            "expert operand layout");
    const auto side=Reduction::choose(m,part.result,part.merge);
    const bool merged=side.fused;
    require(!side.rows || v.rows>=0,"expert workspace has no rank rows");
    auto matrix=[&](Op op){
        const bool gate=op==Op::GateUp;
        auto k=m.key(op,gate?m.hidden:part.width,gate?part.width:m.hidden,part.shards);
        k.cc=part.cc;k.binding_device=part.device;
        if(m.packed_routed){
            k.layout=Layout::InterleavedBank;
            if(gate){k.output=Scalar::F16;k.sum=Sum::LegacyGateF32;}
            else {k.input=Scalar::F16;k.sum=Sum::LegacyDownF16;}
        }else if(biased){
            k.layout=Layout::BiasedRow;k.sum=Sum::VectorF32;
            k.semantics=(sliced?1u:2u)|(v.down_bias>=0?4u:0u)|(gate && part.pair?8u:0u);
            if(!gate && merged)k.semantics|=16u|(part.relay?32u:0u);
        }
        return k;
    };
    auto gate=Step{matrix(Op::GateUp),{v.gate,v.input,v.ranks},v.middle};
    if(v.gate_bias>=0)gate.in.push_back(v.gate_bias);
    auto down=Step{matrix(Op::Down),{v.down,v.middle,v.ranks},merged?v.output:v.rows,merged};
    if(v.down_bias>=0)down.in.push_back(v.down_bias);
    emit(std::move(gate));
    emit(std::move(down));
    if(rows || merged)return;
    Key k=m.key(Op::Reduce,m.route.k,m.hidden,part.shards);
    k.cc=part.cc;k.binding_device=part.device;
    k.semantics=(sliced?1u:2u)|(part.relay?32u:0u);
    emit(Step{k,{v.ranks,v.rows},v.output});
}
}} // namespace p60::moe

