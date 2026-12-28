#pragma once
#include "p60_registry.hpp"
#include <climits>
#include <map>
namespace p60 {
struct LayerSpec {
    int hidden=0,intermediate=0,shared_width=0;
    bool shared_sigmoid=false;
    Act activation=Act::Silu;
    RouteSpec route{};
    Scalar router=Scalar::F16,shared_gate=Scalar::F16;
    // Select the exact XOR/F16 route tree independently of the logit and shared GEMVs.
    bool packed_routed=false;
    bool native_branches=false;
    // ShiftedGLU clamps only the upper gate and both sides of the up
    // branch, then applies alpha inside the sigmoid and offset to up.
    struct Gate {float alpha=1.f,limit=0.f,offset=0.f;} gate;
    static size_t item(Scalar a){return a==Scalar::F32?4:2;}
    void validate() const {
        if(activation==Act::ShiftedGLU && (!std::isfinite(gate.alpha) || !(gate.alpha>0) ||
            !std::isfinite(gate.limit) || !(gate.limit>0) || !std::isfinite(gate.offset) ||
            packed_routed || shared_width || router!=Scalar::F16))
            throw std::invalid_argument("invalid interleaved gate parameters");
        if(native_branches && (!packed_routed || router!=Scalar::F32 ||
               (shared_width && shared_width!=512) || (shared_sigmoid && shared_gate!=Scalar::F32)))
            throw std::invalid_argument("unsupported native shared or router arithmetic");
        if(packed_routed && (!route.native() || hidden!=2048 || intermediate!=512 || activation!=Act::Silu))
            throw std::invalid_argument("unsupported packed route tree");
        if((router!=Scalar::F16 && router!=Scalar::F32) ||
           (shared_gate!=Scalar::F16 && shared_gate!=Scalar::F32) ||
           !route.valid() || hidden<=0 || intermediate<=0 || shared_width<0 || (!shared_width && shared_sigmoid) ||
           hidden>INT_MAX/route.k || intermediate>INT_MAX/route.k ||
           uint64_t(hidden)*std::max(shared_width,intermediate)>UINT64_MAX/6/route.experts ||
           (activation!=Act::Silu && activation!=Act::GeluErf && activation!=Act::Relu && activation!=Act::ShiftedGLU))
             throw std::invalid_argument("unsupported single-token layer");
    }
    Key key(Op op,int cols,int rows,int banks=1) const {
        Key k;k.op=op;k.columns=k.ld=cols;k.rows=rows;k.experts=route.experts;k.k=route.k;
        k.align=16;k.activation=activation;k.shards=banks;
        if(op==Op::Logits){
            k.weights=router;
            if(native_branches)k.sum=Sum::Projection256F32;
        }
        if(op==Op::Reduce)k.sum=Sum::OrderedF32;
        if(route.k%2)k.align=8;
        if(op==Op::Route)k.semantics=unsigned(route.score)|(unsigned(route.post)<<2)|
            (unsigned(route.tie)<<5)|(unsigned(route.group)<<6)|(unsigned(route.selection_bias)<<8);
        if(packed_routed && op==Op::Route){k.sum=Sum::OrderedF32;k.semantics|=1u<<9;}
        if(packed_routed && op==Op::Reduce)k.semantics=1;
        return k;
    }
    uint64_t bank_bytes(int n)const {return uint64_t(hidden)*n*6;}
    size_t page() const {return size_t(hidden)*4;}
};

// Dense and routed blocks are different semantics even when K=1.
// Matrix storage describes the model input. Compute banks are resident
// FP16, including expanded low-bit source blocks.
enum class FeedKind { Linear, Gated, Routed };
enum class WeightEncoding { F16, BF16, MXFP4 };
struct FeedSpec {
    FeedKind kind;
    WeightEncoding encoding;
    LayerSpec matrix;
    static FeedSpec routed(const LayerSpec &m,WeightEncoding format=WeightEncoding::F16){
        m.validate();
        return {FeedKind::Routed,format,m};
    }
    static FeedSpec dense(int hidden,int width,Act act,bool gated,WeightEncoding format){
        require(hidden>0 && width>0 && (act==Act::Silu || act==Act::GeluErf || act==Act::Relu) &&
                uint64_t(hidden)*width<=UINT64_MAX/6,"dense MLP dimensions");
        LayerSpec m;
        m.hidden=hidden;m.intermediate=width;m.activation=act;
        return {gated?FeedKind::Gated:FeedKind::Linear,format,m};
    }
    bool routed()const{return kind==FeedKind::Routed;}
    int selected()const{return routed()?matrix.route.k:1;}
    int experts()const{return routed()?matrix.route.experts:1;}
    bool shared()const{return routed() && matrix.shared_width>0;}
    uint64_t bank_bytes(int width,int banks)const{
        require(width>0 && width<=matrix.intermediate && banks>0 && banks<=experts(),"FFN shard extent");
        const int matrices=kind==FeedKind::Linear?2:3;
        return 2ull*matrices*matrix.hidden*width*banks;
    }
    uint64_t resident_matrices()const{
        return bank_bytes(matrix.intermediate,experts())+(shared()?matrix.bank_bytes(matrix.shared_width):0);
    }
    uint64_t active_matrices()const{
        return bank_bytes(matrix.intermediate,selected())+(shared()?matrix.bank_bytes(matrix.shared_width):0);
    }
};
namespace moe {
// A grouped product issues complete tiles per expert. For each expert
// estimate P(hit) = top-k / bank count, with independent input positions.
// Sum the binomial weights outwards from the mode. This keeps the
// long-panel estimate finite and accounts for zero-occupancy experts.
// This estimate never selects an expert or sizes the routing buffer.
struct RankTiles {
    int experts,selected,width;
    std::map<int,double> estimate;
    RankTiles(int e,int k,int w):experts(e),selected(k),width(w){
        require(k>0 && k<=e && w>0,"grouped product extent");
    }
    double rows(int n){
        if(!n)return 0.;
        auto i=estimate.find(n);
        if(i!=estimate.end())return i->second;
        auto extent=[&](int count){return double((count+width-1)/width)*width;};
        if(selected==experts)return extent(n)*experts;
        const double prob=double(selected)/experts,ratio=prob/(1.-prob);
        const int mode=int((n+1.)*prob);
        double mass=1.,cost=extent(mode),q=1.;
        for(int j=mode;j>0 && q>0.;--j){
            q*=double(j)/(n-j+1)/ratio;mass+=q;cost+=q*extent(j-1);
        }
        q=1.;
        for(int j=mode;j<n && q>0.;++j){
            q*=double(n-j)/(j+1)*ratio;mass+=q;cost+=q*extent(j+1);
        }
        return estimate[n]=experts*cost/mass;
    }
    double prompt(int count,int panel,bool split){
        if(!count)return 0.;
        require(panel>0,"routed panel size");
        auto tile=[&](int n){
            if(!split || n<512)return rows(n);
            int chunk=((n+63)/64)*32;
            return rows(chunk)+rows(n-chunk);
        };
        return (count/panel)*tile(panel)+tile(count%panel);
    }
};
} // namespace moe
} // namespace p60
