#pragma once
// Runtime-independent operator contract. All extents and strides are in elements.
#include "p60_return_shape.hpp"
#include <cstdint>
#include <cstddef>
#include <cmath>
#include <algorithm>
#include <map>
#include <set>
#include <tuple>
#include <cstdio>
#include <cinttypes>
#include <stdexcept>
#include <limits>
#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <utility>
namespace p60 {
inline void require(bool v,const char *why){if(!v)throw std::invalid_argument(why);}
constexpr bool pascal_cc(int cc){return cc==60 || cc==61;}
enum class Scalar:uint8_t { F16, F32, I32 };
enum class Sum:uint8_t { SerialF32, WarpF32, LegacyGateF32, LegacyDownF16, LegacyDenseF16, OrderedF32, Projection256F32, SharedTree, PlaneRmsF32, VectorF32, PairedF16 };
enum class Layout:uint8_t { Row, RowPair, Column256, MappedPacket, Fp16KV, StateF32, Custom, InterleavedBank, HcFourPlanes, GdnBands, SparseFour, PleFour, GdnSections, PackedRows, SparsePacked, GdnColumns, HcStripe512, HcStripe1024, BiasedRow, SinkKV, DensePanel, VoteTiles, GdnPair };
enum class Op:uint8_t { Gemv, Logits, Route, GateUp, Down, Reduce, Shared, Norm, Residual, Activation,
    Head, LayoutCopy, KvAppend, Attention, Index, History, Recur, TransferIn, TransferOut, Publish, Join, HcProject, HcMix, PostProject, MirrorStep, DeltaChain, SparseChain, HeadNormRotary, SigmoidGate, Conv4, DeltaGates, DeltaSplit, DeltaNormGate, TokenEmbedding, TopOne, ResidualNorm, DeltaFront, SharedRouted, DeltaProject, End };
enum class Act:uint8_t { Silu, GeluErf, Relu, SiluClamp, ShiftedGLU };
enum class Score:uint8_t { Softmax, Sigmoid, RawThenSoftmax };
enum class Tie:uint8_t { LowerId, HigherId };
enum class Group:uint8_t { Disabled, Max, SumBestTwo };
enum class Post:uint8_t { None, Sum, Softmax };
enum class Attention:uint8_t { MHA, GQA, MQA, QSA, GDN, MLA, SSM };
enum class Kernel:uint8_t { Unsupported, Serial, Warp, WarpPair, RouteBlock, Route256, PackedGate, PackedDown,
    PackedLocal, Scatter3, LegacyDense, GdnStep, IndexRows, SparseVec, GqaVec, HostBridge, Ordered, Unary, Elementwise, HcPair, HcFold, Tandem, SlotDown, BankGate, BankDown, RankFma, LegacyPair, PanelPair, PanelPairRO, PanelOne, PanelOneRO, HcWord1, HcWord2, HcStream1, HcStream2, HcPlanes, HcPlanesStream, GateRows, GateColumns, GatePlanes, GateStream, Logit256, SharedPairs, SharedTail, PostPairs, PostPacket, PostGrid, PostStriped, MirrorBase, MirrorKeys, MirrorSpare, MirrorEqual, MirrorThree, DeltaTandem, DeltaPrefix, DeltaFirst, DeltaStaged, DeltaPaired, SparsePacks, SparseCount, SparseStripe, MirrorRankFull, MirrorMixed, MirrorStaged, MirrorOwner, MirrorEdges, MirrorJoint, MirrorTeam, MirrorTeamJoin, MirrorPairPublish, MirrorPairGrid, MirrorLastPair, MirrorLastQuad, MirrorLastLogit,
    DeltaJoined, DeltaPanels, DeltaEarly, DeltaStream, DeltaPrior, DeltaStreamPrior, DeltaEarlyPrior,
    MirrorInputStream, MirrorOutputStream,
    DeltaSignal, DeltaStreamSignal, MirrorNested, MirrorForkJoin, MirrorLargeHot, MirrorSmallHot, MirrorBothHot, DeltaNested, DeltaForkJoin, MirrorOwnerFirst, MirrorHelperFirst, DeltaDot, MirrorFour, MirrorFive, MirrorSix, DeltaSolo, DeltaStrips, DeltaExchange, DeltaExchangeRW, DeltaZFirst, DeltaZMiddle, DeltaZReceipt, DeltaZAhead, DeltaTwinPacket, DeltaTwinRaw, MirrorKeepFirst, MirrorKeepLast, MirrorKeepLate, MirrorKeepSingles, MirrorKeepEarly, WarpStreamPtx, PackedGatePtx, PackedDownPtx, AotRow, AotPair, Rows2, Rows4, LocalGate, LocalDown, DualGate, DualDown, ReadRanks, ReadFma, AddRms, ActiveGate, ActiveDown, ActivePairGate, ActivePairDown, RouteColumns, RouteStream, PlaneNorm, HcNatural, HcFourWay, HcInject, BandInput, BandHistory, BandState, BandGate, BandOutput, SparseQkv, SparseIndex, SparseRotateIndex, SparseScores, SparseRank, SparseEmit, SparseAttention, SparseCombine, SparseProjection, BroadcastHc, PleProject, PleScore, PleConv, PleAdd, SectionRead, SectionProject, SectionState, SectionCommit, SectionLeaves, SectionJoin, PlaneInjectNorm, PanelLoad, PanelProduct, PanelReceive, SparseStable, PleScoreOrdered, SectionColumns, HcRead512, HcRead1024, RmsPage, DeltaPage, TokenCursor, Vector4, Vector8, SinkGqa, RankWarp32, HcPanel, RotaryKV, NormalizedKV, PromptPairs, DenseFour, DenseWarp, DenseDuo, RoutedTail, SinkDifference, SinkTile, PromptWarp, SinkSubgroup, RowVote, StatePrefix, StateTail, FirResidual, ExpertCacheL2, ExpertStream, SectionPair, SharedRouted, RemoteLeaves, ReturnRms, RankTile256, RankPair256, DenseStripe, SharedPacket, RankPublish, NormLeaves, PairExpand, MappedWords, ReplyPair, RankBound, StageState, Count };
struct RouteSpec {
    int experts=0,k=0;
    Score score=Score::Softmax;
    Post post=Post::Sum;
    float scale=1.f,clamp=0.f,denominator_bias=0.f;
    int groups=0,keep=0;
    Group group=Group::Disabled;
    Tie tie=Tie::LowerId;
    bool selection_bias=false;
    bool valid() const {
        if(experts<=0 || experts>1024 || k<=0 || k>experts || k>64 ||
           !std::isfinite(scale) || !std::isfinite(clamp) || clamp<0 ||
           !std::isfinite(denominator_bias) || denominator_bias<0)return false;
        if(score!=Score::Softmax && score!=Score::Sigmoid && score!=Score::RawThenSoftmax)return false;
        if(post!=Post::None && post!=Post::Sum && post!=Post::Softmax)return false;
        if(tie!=Tie::LowerId && tie!=Tie::HigherId)return false;
        if((score==Score::RawThenSoftmax)!=(post==Post::Softmax))return false;
        if(post!=Post::Sum && (clamp!=0 || denominator_bias!=0))return false;
        if(group==Group::Disabled)return groups==0 && keep==0;
        return (group==Group::Max || group==Group::SumBestTwo) && groups>0 && groups<=experts &&
            experts%groups==0 && keep>0 && keep<=groups && k<=(experts/groups)*keep &&
            (group!=Group::SumBestTwo || experts/groups>=2);
    }
    bool native() const {
        return experts==256 && k==8 && score==Score::Softmax && post==Post::Sum && !selection_bias &&
               group==Group::Disabled && groups==0 && keep==0 && tie==Tie::LowerId;
    }
};
struct Key {
    Op op=Op::Gemv;
    int cc=60,columns=0,rows=0,ld=0,align=0,experts=0,k=0,tokens=1;
    Scalar weights=Scalar::F16,input=Scalar::F32,output=Scalar::F32;
    Sum sum=Sum::WarpF32;
    Layout layout=Layout::Row;
    Act activation=Act::Silu;
    unsigned semantics=0;
    int shards=1;
    int binding_device=-1; // Set for operands tied to a physical bank within a topology.
    // Byte alignment here is the common lower bound for all vector operands.
    bool valid() const {
        return pascal_cc(cc) && columns>0 && rows>0 && tokens==1 && ld>=columns &&
            align>0 && !(align&(align-1)) && experts>=0 && k>=0 && k<=experts &&
            shards>=1 && int(op)<int(Op::End);
    }
    bool matrix_rows(Kernel impl)const{
        const int n=impl==Kernel::Rows2?2:impl==Kernel::Rows4?4:0;
        return n && valid() && (op==Op::Gemv || op==Op::Head) && weights==Scalar::F16 &&
               input==Scalar::F32 && output==Scalar::F32 && layout==Layout::Row &&
               sum==Sum::WarpF32 && (columns==2048 || columns==4096) && ld==columns &&
               align>=4 && rows>=128 && rows%n==0;
    }
    bool binary_router() const {
        return valid() && op==Op::Logits && columns==2048 && ld==2048 && rows==256 &&
               input==Scalar::F32 && output==Scalar::F32 && weights==Scalar::F32 &&
               sum==Sum::WarpF32 && layout==Layout::Row && align>=4;
    }
    bool ordered_router()const{
        return cc==60 && valid() && op==Op::Route && layout==Layout::Row && binding_device>=0 &&
               columns==256 && ld==columns && rows==8 && experts==256 && k==8 &&
               align>=16 && weights==Scalar::F32 && input==Scalar::F32 && output==Scalar::F32 &&
               sum==Sum::OrderedF32 && semantics==((1u<<9)|(unsigned(Post::Sum)<<2));
    }
    bool native_experts() const {
        return cc==60 && valid() && columns==2048 && rows==512 && ld==2048 && experts==256 && k==8 &&
            input==Scalar::F32 && weights==Scalar::F16 && output==Scalar::F32 && layout==Layout::Row &&
            align>=16 && (activation==Act::Silu || activation==Act::SiluClamp) && sum==Sum::LegacyGateF32;
    }
    std::string identity() const {
        std::ostringstream s;
        s<<"p60-v1/"<<int(op)<<'/'<<cc<<'/'<<columns<<'/'<<rows<<'/'<<ld<<'/'<<align
         <<'/'<<experts<<'/'<<k<<'/'<<tokens<<'/'<<int(weights)<<'/'<<int(input)<<'/'<<int(output)
         <<'/'<<int(sum)<<'/'<<int(layout)<<'/'<<int(activation)<<'/'<<semantics<<'/'<<shards;
        if(binding_device>=0)s<<"/d"<<binding_device;
        return s.str();
    }
};
struct Choice { Kernel impl=Kernel::Unsupported; int threads=0; size_t scratch=0; };
inline Choice route_kernel(const RouteSpec& r,int cc,int tokens,int alignment,bool packed_order){
    if(!pascal_cc(cc) || tokens!=1 || alignment<4 || !r.valid())return {};
    if(packed_order)return cc==60 && r.native()?Choice{Kernel::Route256,32,0}:Choice{};
    return {Kernel::RouteBlock,256,0};
}
inline constexpr int max_history_parts=448;
inline Choice match_shape(const Key &s){
    if(!s.valid())return {};
    if(s.op==Op::TransferIn && s.layout==Layout::MappedPacket && s.semantics==1)
        return s.rows==1 && s.columns%4==0 && s.align>=16?Choice{Kernel::MappedWords,128,0}:Choice{};
    if(s.ordered_router())return {Kernel::Route256,32,0};
    if(s.op==Op::Route && s.layout==Layout::MappedPacket && s.shards>1){
        Key local=s;local.layout=Layout::Row;
        if(local.ordered_router())return {Kernel::RankPublish,160,0};
    }
    if(s.layout==Layout::VoteTiles){
        if(s.op!=Op::Head || s.weights!=Scalar::F16 || s.input!=Scalar::F32 ||
           s.output!=Scalar::I32 || s.ld!=s.columns || s.semantics)return {};
        if((s.sum==Sum::VectorF32 && s.align>=16 && !(s.columns%8)) ||
           (s.sum==Sum::WarpF32 && s.align>=4))return {Kernel::RowVote,256,64};
        return {};
    }
    if(s.layout==Layout::DensePanel){
        if(s.cc!=60 || s.op!=Op::Gemv || s.weights!=Scalar::F16 || s.input!=Scalar::F16 ||
           s.output!=Scalar::F32 || s.sum!=Sum::LegacyDenseF16 || s.ld!=2048 || s.columns!=2048 ||
           s.align<16 || s.rows%4 || s.rows>INT32_MAX/256 || s.semantics)return {};
        return {Kernel::DenseFour,256,128};
    }
    if(s.layout==Layout::BiasedRow){
        if(s.weights!=Scalar::F16 || s.input!=Scalar::F32 || s.output!=Scalar::F32 ||
           s.sum!=Sum::VectorF32 || s.align<16 || s.ld!=s.columns || s.columns%8)return {};
        if(s.op==Op::GateUp || s.op==Op::Down || s.op==Op::Logits || s.op==Op::Head || s.op==Op::Gemv)
            return {Kernel::Vector4,128,0};
        return {};
    }
    if(s.layout==Layout::SinkKV){
        if(s.op==Op::KvAppend && s.columns==64 && s.align>=16 && s.input==Scalar::F32 &&
           s.output==Scalar::F16 && (s.semantics==1 || s.semantics==2))
            return {Kernel::RotaryKV,128,0};
        if(s.op==Op::Attention && s.columns==64 && s.align>=16){
            unsigned mode=s.semantics>>17,parts=(s.semantics>>8)&511u;
            if(!parts || parts>max_history_parts)return {};
            if((s.semantics&128u) && ((s.semantics&17u)!=16u ||
                     (parts!=64 && parts!=128 && parts!=224 && parts!=256)))return {};
            if(!mode)return {Kernel::SinkGqa,128,0};
            const auto rows=1+((s.semantics>>5)&3u);
            if(mode==3 && rows==2 && ((s.semantics&15u)==4u || (s.semantics&15u)==6u || (s.semantics&15u)==8u))
                return {Kernel::SinkSubgroup,128,0};
            if((s.semantics&15u)!=4u || (rows!=2 && rows!=4) || mode>2)return {};
            return {mode==1?Kernel::SinkDifference:Kernel::SinkTile,128,0};
        }
        return {};
    }
    if(s.layout==Layout::PleFour){
        if(s.cc!=60 || s.align<16 || s.ld!=s.columns || s.columns!=2048 || s.shards!=1 ||
           s.output!=Scalar::F32)return {};
        if(s.semantics==512 && s.op==Op::SigmoidGate && s.rows==4 && s.weights==Scalar::F32 &&
           s.sum==Sum::OrderedF32 && s.input==Scalar::F32)return {Kernel::PleScoreOrdered,512,8448};
        if(s.semantics==9 && s.op==Op::Conv4 && s.weights==Scalar::F16 && s.rows==4 &&
           s.sum==Sum::OrderedF32 && s.input==Scalar::F32)return {Kernel::FirResidual,128,4612};
        if(s.semantics!=4)return {};
        if(s.op==Op::Gemv && s.sum==Sum::LegacyDenseF16 && s.input==Scalar::F16 &&
           s.weights==Scalar::F16 && s.rows==10240)return {Kernel::PleProject,256,128};
        if(s.sum!=Sum::OrderedF32 || s.input!=Scalar::F32 || s.rows!=4)return {};
        if(s.op==Op::Conv4 && s.weights==Scalar::F16)return {Kernel::PleConv,128,4612};
        if(s.weights!=Scalar::F32)return {};
        if(s.op==Op::LayoutCopy)return {Kernel::BroadcastHc,128,0};
        if(s.op==Op::SigmoidGate)return {Kernel::PleScore,512,256};
        if(s.op==Op::Residual)return {Kernel::PleAdd,128,0};
        return {};
    }
    if(s.layout==Layout::PackedRows){
        if(s.cc!=60 || s.align<16 || s.ld!=s.columns || s.shards>4 || s.semantics!=1)return {};
        if(s.op==Op::Join && s.rows==1 && s.columns%4==0 && s.input==Scalar::F32 &&
            s.output==Scalar::F32 && s.weights==Scalar::F32 && s.sum==Sum::OrderedF32)
            return {Kernel::PanelReceive,128,0};
        if(s.columns!=2048 || s.input!=Scalar::F16 || s.weights!=Scalar::F16)return {};
        if(s.op==Op::TransferIn && s.rows==1 && s.output==Scalar::F16 && s.sum==Sum::OrderedF32)
            return {Kernel::PanelLoad,128,0};
        if(s.op==Op::Gemv && !(s.rows%4) && s.output==Scalar::F32 && s.sum==Sum::LegacyDenseF16)
            return {Kernel::PanelProduct,256,128};
        return {};
    }
    if(s.layout==Layout::SparseFour && s.semantics==6){
        if(s.cc!=60 || s.align<16 || s.ld!=s.columns || s.shards<1 || s.shards>4 ||
           s.sum!=Sum::OrderedF32 || s.input!=Scalar::F32 || s.weights!=Scalar::F32)return {};
        if(s.op==Op::KvAppend && s.rows==18 && s.columns==256 && s.output==Scalar::F32)
            return {Kernel::SparseEmit,256,1024};
        if(s.op==Op::SigmoidGate && s.rows==16 && s.columns==256 && s.output==Scalar::F16)
            return {Kernel::SparseCombine,256,72};
        return {};
    }
    if(s.layout==Layout::SparseFour && s.semantics==5){
        if(s.cc==60 && s.align>=16 && s.ld==s.columns && s.shards==1 && s.op==Op::Route &&
           s.rows==512 && s.columns>=512 && s.columns<=81920 && !(s.columns%16) &&
           s.sum==Sum::OrderedF32 && s.input==Scalar::F32 && s.weights==Scalar::F32 &&
           s.output==Scalar::F32)return {Kernel::SparseStable,256,0};
        return {};
    }
    if(s.layout==Layout::SparseFour || s.layout==Layout::SparsePacked){
        if(s.layout==Layout::SparsePacked && s.op!=Op::Index &&
           !(s.op==Op::HeadNormRotary && s.rows==5 && s.columns==128))return {};
        if(s.cc!=60 || s.align<16 || s.ld!=s.columns || s.semantics!=4 || s.shards!=1)return {};
        if(s.sum==Sum::LegacyDenseF16 && s.weights==Scalar::F16 && s.input==Scalar::F16 && s.output==Scalar::F32){
            if(s.op==Op::Gemv && s.rows==9216 && s.columns==2048)return {Kernel::SparseQkv,256,128};
            if(s.op==Op::Index && s.rows==640 && s.columns==2048)return {Kernel::SparseIndex,256,32};
            if(s.op==Op::Gemv && s.rows==2048 && s.columns==4096)return {Kernel::SparseProjection,64,0};
            return {};
        }
        if(s.sum!=Sum::OrderedF32 || s.input!=Scalar::F32 || s.weights!=Scalar::F32)return {};
        if(s.output==Scalar::F16 && s.op==Op::SigmoidGate && s.rows==16 && s.columns==256)
            return {Kernel::SparseCombine,256,72};
        if(s.output!=Scalar::F32)return {};
        if(s.op==Op::HeadNormRotary && s.rows==5 && s.columns==128)return {Kernel::SparseRotateIndex,32,640};
        if(s.op==Op::Index && s.columns==128 && s.rows>=16 && s.rows<=81920 && !(s.rows%16))return {Kernel::SparseScores,128,2048};
        if(s.op==Op::Route && s.rows==512 && s.columns>=512 && s.columns<=81920 && !(s.columns%16))return {Kernel::SparseRank,256,0};
        if(s.op==Op::KvAppend && s.rows==18 && s.columns==256)return {Kernel::SparseEmit,256,0};
        if(s.op==Op::Attention && s.rows==16 && s.columns>=256 && s.columns<=2304 && !(s.columns%256))return {Kernel::SparseAttention,512,0};
        return {};
    }
    if((s.layout==Layout::GdnSections || s.layout==Layout::GdnColumns || s.layout==Layout::GdnPair) &&
       s.cc==60 && s.shards==4 && s.align>=16 && s.ld==s.columns && s.output==Scalar::F32){
        if(s.op==Op::Gemv && s.semantics==17 && s.rows==2064 && s.columns==2048 &&
           s.input==Scalar::F16 && s.weights==Scalar::F16 && s.sum==Sum::LegacyDenseF16)
            return {Kernel::StatePrefix,128,0};
        if(s.op==Op::Recur && (s.semantics==17 || s.semantics==18) && s.rows==1024 && s.columns==128 &&
           s.input==Scalar::F32 && s.weights==Scalar::F32 && s.sum==Sum::OrderedF32)
            return {Kernel::StateTail,64,0};
    }
    if(s.layout==Layout::GdnColumns || s.layout==Layout::GdnPair){
        if(s.cc==60 && s.shards==4 && s.align>=16 && s.ld==128 && (s.semantics==16 || s.semantics==19) &&
           s.op==Op::Recur && s.rows==1024 && s.columns==128 && s.input==Scalar::F32 &&
           s.weights==Scalar::F32 && s.output==Scalar::F32 && s.sum==Sum::OrderedF32)
            return s.semantics==19?Choice{Kernel::StageState,192,1096}:
                   Choice{s.layout==Layout::GdnPair?Kernel::SectionPair:Kernel::SectionColumns,64,0};
        return {};
    }
    if(s.layout==Layout::GdnSections){
        if(s.cc==60 && s.shards==4 && s.align>=16 && s.ld==1024 && s.semantics==16 &&
           s.op==Op::DeltaProject && s.weights==Scalar::F16 && s.input==Scalar::F32 && s.output==Scalar::F32 &&
           s.sum==Sum::LegacyDenseF16 && s.rows==2048 && s.columns==1024)
            return {Kernel::NormLeaves,256,2176};
        if(s.cc==60 && s.shards==4 && s.align>=16 && s.ld==1024 && s.semantics==24 &&
           s.op==Op::Gemv && s.weights==Scalar::F16 && s.input==Scalar::F16 && s.output==Scalar::F32 &&
           s.sum==Sum::LegacyDenseF16 && s.rows==2048 && s.columns==1024)
            return {Kernel::RemoteLeaves,128,64};
        if(s.cc!=60 || s.shards!=4 || s.align<16 || s.ld!=s.columns || s.semantics!=16)return {};
        if(s.op==Op::Gemv && s.weights==Scalar::F16 && s.input==Scalar::F16 &&
           s.output==Scalar::F32 && s.sum==Sum::LegacyDenseF16){
            if(s.rows==3088 && s.columns==2048)return {Kernel::SectionProject,256,128};
            if(s.rows==2048 && s.columns==1024)return {Kernel::SectionLeaves,64,32};
        }
        if(s.op==Op::TransferIn && s.rows==1 && s.columns==2048 && s.input==Scalar::F16 &&
           s.output==Scalar::F16 && s.weights==Scalar::F16 && s.sum==Sum::OrderedF32)
            return {Kernel::SectionRead,128,0};
        if(s.input!=Scalar::F32 || s.weights!=Scalar::F32 || s.sum!=Sum::OrderedF32)return {};
        if(s.op==Op::Recur && s.rows==1024 && s.columns==128 && s.output==Scalar::F32)
            return {Kernel::SectionState,64,0};
        if(s.op==Op::DeltaNormGate && s.rows==8 && s.columns==128 && s.output==Scalar::F16)
            return {Kernel::SectionCommit,32,0};
        if(s.op==Op::Join && s.rows==2048 && s.columns==8 && s.output==Scalar::F32)
            return {Kernel::SectionJoin,128,0};
        return {};
    }
    if(s.layout==Layout::GdnBands){
        if(s.align<16 || s.ld!=s.columns || s.semantics!=16 || s.shards!=1)return {};
        if(s.op==Op::Gemv && s.weights==Scalar::F16 && s.input==Scalar::F16 &&
           s.output==Scalar::F32 && s.sum==Sum::LegacyDenseF16){
            if(s.columns==2048 && s.rows==12352)return {Kernel::BandInput,256,128};
            if(s.columns==4096 && s.rows==2048)return {Kernel::BandOutput,64,0};
        }
        if(s.weights==Scalar::F32 && s.input==Scalar::F32 && s.sum==Sum::OrderedF32){
            if(s.op==Op::History && s.columns==4 && s.rows==8192 && s.output==Scalar::F32)
                return {Kernel::BandHistory,32,0};
            if(s.op==Op::Recur && s.columns==128 && s.rows==4096 && s.output==Scalar::F32)
                return {Kernel::BandState,64,1024};
            if(s.op==Op::DeltaNormGate && s.columns==128 && s.rows==32 && s.output==Scalar::F16)
                return {Kernel::BandGate,32,0};
        }
        return {};
    }
    switch(s.op){
        case Op::TokenEmbedding:
            if(s.layout==Layout::Row && s.ld==s.columns && s.weights==Scalar::F16 && s.semantics==1 &&
               s.input==Scalar::I32 && s.output==Scalar::F32 && s.align>=2)
                return {Kernel::TokenCursor,256,0};
            if(s.weights==Scalar::F16 && s.layout==Layout::Row && s.ld==s.columns &&
               s.input==Scalar::I32 && s.output==Scalar::F32 && s.align>=2 && !s.semantics)
                return {Kernel::Elementwise,256,0};
            return {};
        case Op::TopOne:
            if(s.layout==Layout::Row && s.output==Scalar::I32 && s.align>=4 &&
                ((s.input==Scalar::F32 && s.semantics==2 && s.rows==1+(s.columns-1)/1024) ||
                 (s.input==Scalar::I32 && s.semantics==3 && s.rows==1)))return {Kernel::Ordered,256,0};
            if(s.input==Scalar::F32 && s.output==Scalar::I32 && s.layout==Layout::Row &&
               s.rows==1 && s.semantics==1 && s.align>=4)return {Kernel::Ordered,256,0};
            return {};
        case Op::Gemv:case Op::Head:case Op::Logits:
            if(s.sum==Sum::Projection256F32 && s.layout==Layout::Row && s.input==Scalar::F32 &&
               s.weights==Scalar::F32 && s.output==Scalar::F32 && s.columns==2048 && s.ld==2048 &&
               s.align>=8 && !s.semantics && ((s.op==Op::Logits && s.rows==256) ||
               (s.op==Op::Gemv && s.rows==1)))return {Kernel::Logit256,256,0};
            if((s.op==Op::Gemv || s.op==Op::Head) && s.sum==Sum::LegacyDenseF16 && s.columns==2048 &&
               !(s.rows%4) && s.ld==2048 && s.input==Scalar::F16 && s.weights==Scalar::F16 &&
               s.output==Scalar::F32 && s.layout==Layout::Row && s.align>=16 && s.semantics<=1 &&
               s.rows<=INT32_MAX/256)return {Kernel::LegacyPair,256,0};
            if(s.op==Op::Gemv && s.sum==Sum::LegacyDenseF16 && s.columns==4096 && s.rows==2048 &&
               s.ld==4096 && s.input==Scalar::F16 && s.weights==Scalar::F16 && s.output==Scalar::F32 &&
               s.layout==Layout::Row && s.align>=16 && !s.semantics)return {Kernel::LegacyDense,64,0};
            if(s.input!=Scalar::F32 || s.output!=Scalar::F32 || s.layout!=Layout::Row || s.align<2)return {};
            if(s.weights==Scalar::F32 && s.align>=4 && s.sum==Sum::WarpF32)return {Kernel::Warp,128,0};
            if(s.weights!=Scalar::F16)return {};
            if(s.sum==Sum::SerialF32)return {Kernel::Serial,128,0};
            if(s.sum==Sum::WarpF32)return {s.align>=4 && !(s.ld%2) && !(s.columns%64)?
                                          Kernel::WarpPair:Kernel::Warp,128,0};
            return {};
        case Op::SharedRouted:
            if(s.cc==60 && s.activation==Act::Silu && s.input==Scalar::F32 && s.weights==Scalar::F16 &&
               s.output==Scalar::F16 && s.layout==Layout::InterleavedBank && s.experts==256 && s.k==8 &&
               s.columns==2048 && s.ld==2048 && s.rows==512 && s.sum==Sum::LegacyGateF32 &&
               s.binding_device>=0 && s.align>=16 && ((s.semantics&~12u)==1 || (s.semantics&~12u)==2))
                return {Kernel::SharedRouted,128,(s.semantics&4u)?160u:128u};
            return {};
        case Op::GateUp:case Op::Shared:
            if(s.sum==Sum::PairedF16 && s.cc==60 && s.columns==2048 && s.ld==2048 &&
               s.rows==512 && s.activation==Act::Silu && s.input==Scalar::F32 &&
               s.weights==Scalar::F16 && s.align>=16 && s.semantics==32 &&
               s.op==Op::GateUp && s.layout==Layout::InterleavedBank && s.experts==256 &&
               s.k==8 && s.output==Scalar::F16)return {Kernel::PromptWarp,256,0};
            if(s.sum==Sum::PairedF16 && s.cc==60 && s.columns==2048 && s.ld==2048 &&
               s.rows==512 && s.activation==Act::Silu && s.input==Scalar::F32 &&
               s.weights==Scalar::F16 && s.align>=16 && !s.semantics &&
               ((s.op==Op::Shared && s.layout==Layout::Row && s.experts==1 && s.k==1 && s.output==Scalar::F32) ||
                (s.op==Op::GateUp && s.layout==Layout::InterleavedBank && s.experts==256 &&
                 s.k==8 && s.output==Scalar::F16)))return {Kernel::PromptPairs,256,8*2*sizeof(float)};
            if(s.op==Op::Shared && s.sum==Sum::LegacyGateF32 && s.layout==Layout::Row &&
               s.columns==2048 && s.ld==2048 && s.rows==512 && s.experts==1 && s.k==1 &&
               s.activation==Act::Silu && s.input==Scalar::F32 && s.weights==Scalar::F16 &&
               s.output==Scalar::F32 && s.align>=16 && !s.semantics)
                return {Kernel::SharedPairs,128,512*sizeof(float)};
            if(s.op==Op::GateUp && s.input==Scalar::F32 && s.output==Scalar::F16 &&
               s.sum==Sum::LegacyGateF32 && s.columns==2048 && s.ld==2048 && s.rows==512 &&
               (s.activation==Act::Silu || s.activation==Act::SiluClamp) && s.align>=16 &&
               s.experts==256 && s.k==8 && s.shards==4 && s.weights==Scalar::F16 &&
               s.semantics>=32 && s.semantics<=36 && (s.layout==Layout::Column256 || s.layout==Layout::Row))
                return {s.layout==Layout::Column256?Kernel::GateColumns:Kernel::GateRows,128,4096};
            if(s.op==Op::GateUp && s.layout==Layout::InterleavedBank && s.columns==2048 &&
               s.rows==512 && s.ld==2048 && s.experts==256 && s.k==8 && s.input==Scalar::F32 &&
               s.weights==Scalar::F16 && s.output==Scalar::F16 && s.sum==Sum::LegacyGateF32 &&
               s.activation==Act::Silu && s.align>=16)return {Kernel::BankGate,128,8192};
            if(s.native_experts() && s.op==Op::GateUp){
                if(s.shards==4 && s.semantics==1)return {Kernel::Scatter3,128,4*512*2};
                if(s.shards==1 && !s.semantics)return {Kernel::PackedLocal,128,8*512*2};
                return {};
            }
            if(s.weights!=Scalar::F16 || s.layout!=Layout::Row || s.sum!=Sum::WarpF32 ||
               s.input!=Scalar::F32 || s.output!=Scalar::F32 || !s.experts || !s.k ||
               (s.activation!=Act::Silu && s.activation!=Act::GeluErf && s.activation!=Act::Relu))return {};
            return {Kernel::PackedGate,128,size_t(s.k)*s.rows*sizeof(float)};
        case Op::Down:
            if(s.cc==60 && s.sum==Sum::SharedTree && s.layout==Layout::InterleavedBank &&
               s.columns==512 && s.ld==512 && s.rows==2048 && s.experts==256 && s.k==8 && s.align>=16 &&
               s.input==Scalar::F16 && s.weights==Scalar::F16 && s.output==Scalar::F32 && !s.semantics)
                return {Kernel::RoutedTail,128,0};
            if(s.cc==60 && s.sum==Sum::SharedTree && s.layout==Layout::Row && s.columns==512 &&
               s.ld==512 && s.rows==2048 && s.experts==1 && s.k==1 && s.align>=16 &&
               s.input==Scalar::F16 && s.weights==Scalar::F16 && s.output==Scalar::F32 && s.semantics==1)
                return {Kernel::SharedPacket,128,0};
            if(s.sum==Sum::SharedTree && s.layout==Layout::Row && s.columns==512 &&
               s.ld==512 && s.rows==2048 && s.experts==1 && s.k==1 && s.align>=16 &&
               s.input==Scalar::F32 && s.weights==Scalar::F16 && s.output==Scalar::F32 && !s.semantics)
                return {Kernel::SharedTail,128,0};
            if(s.layout==Layout::InterleavedBank && s.columns==512 && s.rows==2048 && s.ld==512 &&
               s.experts==256 && s.k==8 && s.input==Scalar::F16 && s.output==Scalar::F32 &&
               s.weights==Scalar::F16 && s.sum==Sum::LegacyDownF16 && s.align>=16)
                return {Kernel::BankDown,128,0};
            if(s.columns==512 && s.rows==2048 && s.ld==512 && s.input==Scalar::F16 &&
               s.weights==Scalar::F16 && s.output==Scalar::F32 && s.sum==Sum::LegacyDownF16 &&
               s.layout==Layout::Row && s.align>=16 && s.experts==256 && s.k==8 && s.shards==4 &&
               s.semantics==1)return {Kernel::SlotDown,128,0};
            if(s.input!=Scalar::F32 || s.output!=Scalar::F32 || s.weights!=Scalar::F16 ||
               s.sum!=Sum::WarpF32 || s.layout!=Layout::Row || !s.experts || !s.k)return {};
            return {Kernel::PackedDown,128,0};
        case Op::Reduce:
            if(s.layout==Layout::MappedPacket){
                if(s.k!=8 || s.columns!=8 || s.rows%32 || s.sum!=Sum::OrderedF32 ||
                   s.input!=Scalar::F32 || s.output!=Scalar::F32)return {};
                if(!s.semantics)return Choice{Kernel::ReadRanks,128,0};
                if(s.semantics==1 && s.rows==2048)return Choice{Kernel::ReadFma,128,0};
                return {};
            }
            if(s.semantics==1)return s.k==8 && s.columns==8 && s.rows==2048 && s.input==Scalar::F32 &&
               s.output==Scalar::F32 && s.sum==Sum::OrderedF32?Choice{Kernel::RankFma,128,0}:Choice{};
            if(s.semantics)return {};
            return s.sum==Sum::OrderedF32 && s.input==Scalar::F32 && s.output==Scalar::F32?
                    Choice{Kernel::Ordered,128,0}:Choice{};
        case Op::DeltaFront:
            // 128 channels per head. Rows are V heads and semantics counts
            // the paired Q/K heads, including cyclic repetition.
            if(s.weights==Scalar::F32 && s.input==Scalar::F32 && s.output==Scalar::F32 &&
               (s.layout==Layout::Row || s.layout==Layout::MappedPacket) &&
               s.columns==128 && s.ld==128 && s.align>=16 &&
               s.sum==Sum::WarpF32 && s.rows<=65535 && s.semantics>0 && s.rows%s.semantics==0)
                return {s.layout==Layout::MappedPacket?Kernel::DeltaPage:Kernel::Unary,256,0};
            return {};
        case Op::Conv4:case Op::DeltaGates:case Op::DeltaSplit:case Op::DeltaNormGate:
            if(s.weights!=Scalar::F32 || s.input!=Scalar::F32 || s.output!=Scalar::F32 ||
               s.layout!=Layout::Row || s.ld!=s.columns || s.semantics || s.sum!=Sum::WarpF32)return {};
            if(s.op==Op::Conv4 && s.columns==4 && s.rows%128==0 && s.rows/128<=3*65535)return {Kernel::Unary,128,0};
            if(s.op==Op::DeltaGates && s.columns<=65535 && s.rows==1)return {Kernel::Unary,32,0};
            if(s.columns==128 && ((s.op==Op::DeltaSplit && s.rows>=3 && s.rows<=3*65535) ||
               (s.op==Op::DeltaNormGate && s.rows<=65535)))return {Kernel::Unary,256,0};
            return {};
        case Op::HeadNormRotary:case Op::SigmoidGate:
            if(s.weights!=Scalar::F32 || s.input!=Scalar::F32 || s.output!=Scalar::F32 ||
               s.layout!=Layout::Row || s.columns>256 || s.semantics>1 || s.sum!=Sum::WarpF32)return {};
            return {Kernel::Unary,s.op==Op::HeadNormRotary?256:128,0};
        case Op::ResidualNorm:
            if(s.input==Scalar::F32 && s.weights==Scalar::F32 && s.output==Scalar::F32 &&
               s.align>=16 && s.rows==1 && s.ld==s.columns && relay::ReturnShape::normalized(s.columns) &&
               s.layout==Layout::MappedPacket && s.sum==Sum::WarpF32 && relay::ReturnShape::bucket(s.shards) && s.semantics<8)
                return {Kernel::ReturnRms,256,size_t(s.columns)*4+32};
            if(s.layout==Layout::HcFourPlanes && s.input==Scalar::F32 && s.output==Scalar::F32 &&
               s.weights==Scalar::F32 && s.rows==4 && s.columns==2048 && s.ld==2048 &&
               s.align>=16 && s.semantics==4 && s.sum==Sum::PlaneRmsF32)
                return {Kernel::PlaneInjectNorm,512,64};
            if(s.input==Scalar::F32 && s.output==Scalar::F32 && s.weights==Scalar::F32 &&
               s.rows==1 && s.ld==s.columns && s.sum==Sum::WarpF32 && s.layout==Layout::Row &&
               (s.columns==1024 || s.columns==2048 || s.columns==4096))return {Kernel::AddRms,256,0};
            return {};
        case Op::Norm:case Op::Residual:case Op::Activation:
            if(s.op==Op::Norm && s.layout==Layout::MappedPacket && s.weights==Scalar::F32 &&
               s.input==Scalar::F32 && s.output==Scalar::F32 && s.rows==1 && s.columns==s.ld &&
               s.sum==Sum::WarpF32 && s.align>=16 && s.semantics==2)
                return {Kernel::RmsPage,256,32};
            if(s.layout==Layout::HcFourPlanes && s.input==Scalar::F32 && s.output==Scalar::F32 &&
               s.weights==Scalar::F32 && s.rows==4 && s.columns==2048 && s.ld==2048 &&
               s.align>=16 && s.semantics==4 && s.sum==Sum::PlaneRmsF32){
                if(s.op==Op::Norm)return {Kernel::PlaneNorm,512,64};
                if(s.op==Op::Residual)return {Kernel::HcInject,128,0};
            }
            if(s.input!=Scalar::F32 || s.output!=Scalar::F32 || s.layout!=Layout::Row ||
               (s.op==Op::Norm && s.sum!=Sum::WarpF32))return {};
            if(s.op==Op::Activation && s.activation!=Act::Silu && s.activation!=Act::GeluErf && s.activation!=Act::Relu)return {};
            return {Kernel::Unary,s.op==Op::Norm?256:128,0};
        case Op::LayoutCopy:
            if(s.input==Scalar::F16 && s.output==Scalar::F16 && s.layout==Layout::Row &&
               s.align>=2 && s.semantics<=1)return {Kernel::Elementwise,128,0};
            return {};
        case Op::KvAppend:
            if(s.layout==Layout::Fp16KV && s.input==Scalar::F32 && s.output==Scalar::F16){
                if(s.semantics==1 && s.weights==Scalar::F32 && s.columns<=256)
                    return {Kernel::NormalizedKV,256,0};
                if(!s.semantics)return {Kernel::Elementwise,128,0};
            }
            return {};
        case Op::SparseChain:
            if(s.columns==2048 && s.rows==4096 && s.ld==2048 && s.align>=16 && !s.experts && !s.k &&
               s.input==Scalar::F32 && s.output==Scalar::F32 && s.weights==Scalar::F16 && s.sum==Sum::LegacyDenseF16 &&
               s.layout==Layout::Fp16KV && s.shards==1 && s.semantics==1)
                return {Kernel::SparsePacks,256,0};
            return {};
        case Op::DeltaChain:
            if(s.columns==2048 && s.rows==12288 && s.ld==2048 && s.align>=16 && !s.experts && !s.k &&
               s.input==Scalar::F32 && s.output==Scalar::F32 && s.weights==Scalar::F16 && s.sum==Sum::LegacyDenseF16 &&
               s.layout==Layout::StateF32 && (s.shards==3 || s.shards==4) && s.semantics==1 && s.activation==Act::Silu)
                return {s.shards==4?Kernel::DeltaJoined:Kernel::DeltaTandem,128,0};
            return {};
        case Op::MirrorStep:
            if(s.columns==2048 && s.rows==512 && s.ld==2048 && s.align>=16 && s.experts==256 && s.k==8 &&
               s.input==Scalar::F32 && s.output==Scalar::F32 && s.weights==Scalar::F16 && s.sum==Sum::LegacyGateF32 &&
               s.layout==Layout::Column256 && s.shards>=4 && s.shards<=7 && s.semantics==1 && s.activation==Act::Silu)
                return {s.shards==4?Kernel::MirrorBase:s.shards==5?Kernel::MirrorFour:
                        s.shards==6?Kernel::MirrorFive:Kernel::MirrorSix,128,0};
            return {};
        case Op::PostProject:
            if(s.layout==Layout::RowPair && s.weights==Scalar::F16 && s.input==Scalar::F32 &&
               s.output==Scalar::F32 && s.sum==Sum::LegacyDenseF16 && s.columns==8192 && s.ld==8192 &&
               s.rows==260 && s.semantics==4 && s.align>=16 && !s.experts && !s.k && s.shards==1)
                return {Kernel::PostPairs,256,16384};
            return {};
        case Op::HcProject:
            if((s.layout==Layout::Row || s.layout==Layout::HcStripe512 || s.layout==Layout::HcStripe1024) &&
               s.cc==60 && s.weights==Scalar::F16 && s.input==Scalar::F32 && s.output==Scalar::F32 &&
               s.sum==Sum::LegacyDenseF16 && s.columns==8192 && s.ld==8192 &&
               (s.rows==260 || s.rows==256) && s.align>=16){
                if(s.layout==Layout::Row && s.rows==260 && s.shards==4 && s.semantics==(772u|2048u))
                    return {Kernel::HcPanel,320,18592u};
                const bool direct=s.semantics&1024u;
                const unsigned mode=s.semantics&~1024u;
                if(s.shards==4 && s.rows==260 && mode==772)
                    return {Kernel::HcPanel,256,direct?1152u:17536u};
                if(s.shards==1 && (mode==260 || mode==516))
                    return {Kernel::HcPanel,256,direct?192u:16576u};
            }
            if((s.layout==Layout::Row || s.layout==Layout::HcStripe512 || s.layout==Layout::HcStripe1024) && s.weights==Scalar::F16 && s.input==Scalar::F16 &&
               s.output==Scalar::F32 && s.sum==Sum::LegacyDenseF16 && s.columns==8192 && s.ld==8192 &&
               (s.rows==260 || s.rows==256) && s.semantics==4 && s.align>=16){
                if(s.layout==Layout::HcStripe512)return {Kernel::HcRead512,64,32};
                if(s.layout==Layout::HcStripe1024)return {Kernel::HcRead1024,64,32};
                return {Kernel::HcNatural,64,32};
            }
            if(s.layout==Layout::RowPair && s.weights==Scalar::F16 && s.input==Scalar::F32 &&
               s.output==Scalar::F32 && s.sum==Sum::LegacyDenseF16 && s.columns==8192 && s.ld==8192 &&
               s.rows==260 && s.semantics==4 && s.align>=16)return {Kernel::HcPair,256,64};
            return {};
        case Op::HcMix:
            if(s.layout==Layout::HcFourPlanes && s.weights==Scalar::F16 && s.input==Scalar::F16 &&
               s.output==Scalar::F32 && s.sum==Sum::LegacyDenseF16 && s.columns==256 && s.ld==256 &&
               s.rows==8192 && (s.semantics==8 || s.semantics==264) && s.align>=16)
                return {s.semantics==264?Kernel::PairExpand:Kernel::HcFourWay,256,256};
            if(s.layout==Layout::Column256 && s.weights==Scalar::F16 && s.input==Scalar::F16 &&
               s.output==Scalar::F32 && s.sum==Sum::LegacyDenseF16 && s.columns==256 && s.ld==256 &&
               s.rows==8192 && (s.semantics==4 || s.semantics==16) && s.align>=16)
                return {Kernel::HcFold,int(32*s.semantics),0};
            return {};
        case Op::History:case Op::Recur:
            if(s.layout==Layout::StateF32 && s.columns==128 && s.rows==32 && s.semantics==2 &&
               s.input==Scalar::F32 && s.output==Scalar::F32 && s.sum==Sum::OrderedF32 &&
               s.weights==Scalar::F16 && s.ld==128 && s.align>=8)return {Kernel::Tandem,128,0};
            if(s.op==Op::Recur && s.layout==Layout::StateF32 && s.columns==128 && s.rows<=65535 &&
               (s.semantics&255)==1 && (s.semantics>>8)>0 && s.rows%(s.semantics>>8)==0)
                return {Kernel::GdnStep,128,0};
            if(s.layout==Layout::StateF32 && s.columns==128 && s.rows==32 && s.semantics==1)
                return {Kernel::GdnStep,128,0};
            return {};
        case Op::Index:
            if(s.columns==128 && s.rows==4 && s.ld==128 && s.layout==Layout::Fp16KV &&
               s.semantics==512 && s.sum==Sum::OrderedF32 && s.align>=8 && s.weights==Scalar::F16 &&
               s.input==Scalar::F32 && s.output==Scalar::F32)return {Kernel::IndexRows,128,0};
            return {};
        case Op::Attention:
            if(s.layout!=Layout::Fp16KV || s.weights!=Scalar::F16 || s.input!=Scalar::F32 || s.output!=Scalar::F32)return {};
            if(s.semantics==unsigned(Attention::QSA) && s.columns==256 && s.rows==16)
                return {Kernel::SparseVec,128,0};
            if(s.semantics<=unsigned(Attention::MQA) && s.columns<=256 && s.sum==Sum::WarpF32)
                return {Kernel::GqaVec,128,0};
            return {};
        case Op::Join:
            if(s.semantics==2 && s.input==Scalar::I32 && s.output==Scalar::I32 &&
               s.rows==1 && s.columns==s.shards && s.layout==Layout::MappedPacket)return {Kernel::Ordered,256,0};
            return s.semantics==0?Choice{Kernel::HostBridge,0,0}:Choice{};
        case Op::TransferIn:case Op::TransferOut:case Op::Publish:
            return {Kernel::HostBridge,0,0};
        default:return {};
    }
}
// SM61 accepts FP16 storage with the generic FP32 reduction order.
// No implicit translation of an SM60 half2 contract to a different sum.
inline Choice lookup(const Key &s){
    const auto c=match_shape(s);
    if(s.cc!=61)return c;
    switch(c.impl){
        case Kernel::Serial:case Kernel::Warp:case Kernel::WarpPair:
        case Kernel::PackedGate:case Kernel::PackedDown:case Kernel::Ordered:
        case Kernel::HostBridge:case Kernel::MappedWords:case Kernel::Unary:case Kernel::Elementwise:
        case Kernel::GqaVec:case Kernel::GdnStep:case Kernel::ReadRanks:
        case Kernel::AddRms:case Kernel::Vector4:case Kernel::Vector8:case Kernel::SinkGqa:
        case Kernel::RotaryKV:case Kernel::NormalizedKV:return c;
        default:return {};
    }
}
struct Device {
    int id=-1,cc=0,root=-1,numa=-1;
    uint64_t total=0,free=0,reserved=0,state=0;
    double bytes_us=0,host_bytes_us=0,launch_us=0;
    uint64_t host_reference=0;
    double host_median=0,host_p90=0;
    double fp32_ops_us=0; // peak FMA throughput for compute estimates only
    double link_bytes_us=0,root_bytes_us=0; // estimated one-direction DMA payload
    uint64_t remaining() const {
        if(!pascal_cc(cc) || !total || free>total || reserved>free || state>free-reserved)return 0;
        return free-reserved-state;
    }
};
struct Bank {int device,begin,count; uint64_t bytes; double estimated_us;};
struct Slot {int device,local; uint64_t byte_offset;};
struct Placement {std::vector<Bank> banks; std::vector<Slot> address;};
inline Placement distribute(const std::vector<Device>& cards,int origin,int hidden,int intermediate,
                             int experts,int k,size_t per_worker=0,size_t slot_bytes=sizeof(Slot)+sizeof(int)+sizeof(float),bool rank_exchange=false,bool mapped_view=false,uint64_t shared_bytes=0){
    // Assign one set of immutable matrices per logical expert, in contiguous per-card spans.
    if(hidden<=0 || intermediate<=0 || experts<1 || experts>1024 || k<1 || k>experts ||
       uint64_t(hidden)*intermediate>UINT64_MAX/6/experts)throw std::invalid_argument("expert dimensions");
    const uint64_t bytes=uint64_t(hidden)*intermediate*6;
    const auto it=std::find_if(cards.begin(),cards.end(),[=](auto &d){return d.id==origin;});
    if(it==cards.end() || !it->remaining())throw std::invalid_argument("unknown or full owner");
    const auto &owner=*it;
    std::vector<int> counts(cards.size());
    std::vector<double> finish(cards.size());
    for(size_t i=0;i<cards.size();++i){
        if(cards[i].id<0)throw std::invalid_argument("invalid device id");
        for(size_t j=0;j<i;++j)if(cards[i].id==cards[j].id)throw std::invalid_argument("duplicate device");
    }
    // Ranked workers copy the request exactly once and write only selected
    // rows. The origin publishes one request, then consumes one shared page.
    // Count all prospective peers at binding time so earlier devices do not
    // keep an obsolete lower price after the last bank joins a busy port.
    std::vector<int> siblings(cards.size());
    if(rank_exchange){
        for(size_t i=0;i<cards.size();++i)for(size_t j=0;j<cards.size();++j){
            if(i!=j && cards[j].id!=origin && cards[j].remaining()>=per_worker &&
               cards[j].remaining()-per_worker>=bytes && cards[i].root>=0 && cards[j].root==cards[i].root)
                ++siblings[i];
        }
    }
    for(int assigned=0;assigned<experts;++assigned){
        size_t best=cards.size();double low=std::numeric_limits<double>::infinity();
        for(size_t i=0;i<cards.size();++i){
            auto &d=cards[i];
            if(d.remaining()<per_worker || uint64_t(counts[i]+1)>(d.remaining()-per_worker)/bytes ||
               !(d.bytes_us>0 && d.launch_us>=0))continue;
            const double fraction=double(counts[i]+1)/experts;
            const double active=double(k)*fraction;
            double bridge=0,compute=active*bytes/d.bytes_us;
            if(rank_exchange){
                // Uniform k-of-E without replacement. Score the mean plus one
                // standard deviation, not a trace of previously selected ids.
                const double variance=experts>1?active*(1.-fraction)*(experts-k)/(experts-1):0.;
                compute+=std::sqrt(variance)*bytes/d.bytes_us;
                const double packet=4.*hidden+double(slot_bytes)*k;
                if(d.id==origin){
                    compute+=double(shared_bytes)/d.bytes_us;
                    if(d.host_bytes_us>0){
                        double received=mapped_view?k-active:double(k);
                        bridge=(packet+4.*hidden*received)/d.host_bytes_us;
                    }
                }else{
                    if(!(d.host_bytes_us>0 && owner.host_bytes_us>0))continue;
                    const double rate=std::min(d.host_bytes_us,owner.host_bytes_us);
                    const double traffic=packet+4.*hidden*active;
                    bridge=d.host_reference?std::max(traffic/rate,d.host_median+(traffic-d.host_reference)/rate):
                        traffic/rate+d.launch_us;
                    if(!d.host_reference && owner.numa!=d.numa)bridge+=traffic/d.host_bytes_us;
                    bridge+=traffic*siblings[i]/(2*d.host_bytes_us);
                }
            }else if(d.id!=origin){
                if(!(d.host_bytes_us>0 && owner.host_bytes_us>0))continue;
                const double traffic=2*(hidden*4.0+double(slot_bytes)*k)+hidden*8.0*k;
                const double rate=std::min(d.host_bytes_us,owner.host_bytes_us);
                bridge=d.host_reference?std::max(traffic/rate,d.host_median+(traffic-d.host_reference)/rate):
                                        traffic/rate+d.launch_us;
                if(!d.host_reference && owner.numa!=d.numa)bridge+=traffic/d.host_bytes_us;
                for(size_t j=0;j<cards.size();++j)if(i!=j && counts[j] && cards[j].id!=origin &&
                        cards[j].root==d.root && d.root>=0)bridge+=traffic/(2*d.host_bytes_us);
            }
            const double t=d.launch_us*2+compute+bridge;
            if(t<low){best=i;low=t;}
        }
        if(best==cards.size())throw std::runtime_error("no legal GPU placement");
        ++counts[best];finish[best]=low;
    }
    Placement result;
    for(size_t i=0;i<cards.size();++i)if(counts[i]){
        result.banks.push_back({cards[i].id,int(result.address.size()),counts[i],bytes*counts[i],finish[i]});
        for(int j=0;j<counts[i];++j)result.address.push_back({cards[i].id,j,bytes*j});
    }
    return result;
}
// The supplied key, numeric order and compatibility set are checked even for a cached result.
// Timings must come from a measured offline run. No I/O or searches occur in a token launch.
class Registry {
    struct Record {std::string key;Kernel kernel;int threads;double us;};
    std::vector<Record> rows,priors;
    std::string scope;
    std::string identity(const Key &shape)const{
        return scope.empty()?shape.identity():"pascal-v2/"+scope+"/"+shape.identity();
    }
    static bool legal(const Key &k,Choice c) {
        const auto d=lookup(k);
        if(d.impl==Kernel::Unsupported || c.threads<32 || c.threads>512 || c.threads%32)return false;
        if(d.impl==Kernel::RankPublish)
            return c.threads==160 && (c.impl==d.impl || c.impl==Kernel::RankBound);
        if(d.impl==Kernel::Route256)
            return (c.impl==Kernel::Route256 && c.threads==32) ||
                   (c.impl==Kernel::RankTile256 && c.threads==128) ||
                   (c.impl==Kernel::RankPair256 && c.threads==32);
        if(d.impl==Kernel::DenseFour)
            return (c.impl==Kernel::DenseFour && c.threads==256) ||
                   (c.threads==128 && (c.impl==Kernel::DenseStripe || c.impl==Kernel::DenseWarp || (c.impl==Kernel::DenseDuo && !(k.rows%8))));
        if(d.impl==Kernel::Vector4 && (c.impl==Kernel::Vector4 || c.impl==Kernel::Vector8))
            return (k.op!=Op::GateUp || !(k.semantics&8u) || c.impl==Kernel::Vector4) &&
                (c.threads==64 || c.threads==128 || c.threads==256);
        if((d.impl==Kernel::GateRows || d.impl==Kernel::GateColumns) &&
           (c.impl==Kernel::GatePlanes || c.impl==Kernel::GateStream))
            return c.threads==128 || c.threads==256;
        if(d.impl==Kernel::SparsePacks && c.impl>=Kernel::SparsePacks && c.impl<=Kernel::SparseStripe)
            return c.threads==256;
        if(d.impl==Kernel::DeltaTandem && c.impl>=Kernel::DeltaTandem && c.impl<=Kernel::DeltaPaired)
            return c.threads==128;
        if(d.impl==Kernel::DeltaJoined && (c.impl==Kernel::DeltaSolo ||
                c.impl==Kernel::DeltaExchange || c.impl==Kernel::DeltaExchangeRW))return c.threads==32;
        if(d.impl==Kernel::DeltaJoined && c.impl>=Kernel::DeltaZFirst && c.impl<=Kernel::DeltaTwinRaw)
            return c.threads==128;
        if(d.impl==Kernel::DeltaJoined && ((c.impl>=Kernel::DeltaJoined && c.impl<=Kernel::DeltaEarlyPrior) ||
                c.impl==Kernel::DeltaSignal || c.impl==Kernel::DeltaStreamSignal ||
                c.impl==Kernel::DeltaNested || c.impl==Kernel::DeltaForkJoin || c.impl==Kernel::DeltaDot || c.impl==Kernel::DeltaStrips))
            return c.threads==128;
        if(d.impl==Kernel::MirrorSix && c.impl>=Kernel::MirrorKeepFirst && c.impl<=Kernel::MirrorKeepEarly)
            return c.threads==128;
        if(d.impl==Kernel::MirrorBase && ((c.impl>=Kernel::MirrorBase && c.impl<=Kernel::MirrorThree) ||
                (c.impl>=Kernel::MirrorRankFull && c.impl<=Kernel::MirrorLastLogit) ||
                c.impl==Kernel::MirrorInputStream || c.impl==Kernel::MirrorOutputStream ||
                c.impl==Kernel::MirrorNested || c.impl==Kernel::MirrorForkJoin ||
                (c.impl>=Kernel::MirrorLargeHot && c.impl<=Kernel::MirrorBothHot) ||
                c.impl==Kernel::MirrorOwnerFirst || c.impl==Kernel::MirrorHelperFirst))
            return c.threads==128;
        if(d.impl==Kernel::PostPairs && (c.impl==Kernel::PostPacket || c.impl==Kernel::PostGrid || c.impl==Kernel::PostStriped))
            return c.threads==256;
        if(d.impl==Kernel::HcPair && c.impl>=Kernel::HcWord1 && c.impl<=Kernel::HcStream2)
            return c.threads==256;
        if(d.impl==Kernel::HcFold && (c.impl==Kernel::HcPlanes || c.impl==Kernel::HcPlanesStream))
            return c.threads==256 || c.threads==512 || (k.semantics==4 && c.threads==128);
        if(d.impl==Kernel::LegacyPair || d.impl==Kernel::LegacyDense){
            int lanes=(c.impl==Kernel::PanelPair || c.impl==Kernel::PanelPairRO)?64:
                      (c.impl==Kernel::PanelOne || c.impl==Kernel::PanelOneRO)?32:0;
            if(lanes){
                int tile=c.threads/lanes;
                return (tile==4 || tile==8) && !(k.rows%tile) && !k.semantics && c.threads==lanes*tile;
            }
        }
        if(d.impl==Kernel::Logit256 && (c.impl==Kernel::RouteColumns || c.impl==Kernel::RouteStream))
            return k.op==Op::Logits && k.rows==256 && k.align>=16 && (c.threads==64 || c.threads==128);
        if(d.impl==Kernel::BankGate || d.impl==Kernel::BankDown){
            if(c.impl==d.impl)return c.threads==d.threads;
            const bool gate=d.impl==Kernel::BankGate;
            if(c.impl==Kernel::ReplyPair)return !gate && k.binding_device>=0 && k.k==8 &&
                k.cc==60 && k.rows==2048 && k.columns==512 && (c.threads==64 || c.threads==128);
            return k.binding_device>=0 && k.k==8 && k.cc==60 &&
                (c.impl==(gate?Kernel::ActiveGate:Kernel::ActiveDown) ||
                 c.impl==(gate?Kernel::ActivePairGate:Kernel::ActivePairDown) ||
                 (gate && (c.impl==Kernel::ExpertCacheL2 || c.impl==Kernel::ExpertStream))) &&
                (c.threads==64 || c.threads==128 || c.threads==256);
        }
        if(d.impl==Kernel::PackedGate || d.impl==Kernel::PackedDown){
            const Kernel stream=d.impl==Kernel::PackedGate?Kernel::PackedGatePtx:Kernel::PackedDownPtx;
            const bool gate=d.impl==Kernel::PackedGate;
            const bool compact=k.k>=2 && k.k<=32 && k.sum==Sum::WarpF32 && k.binding_device>=0 &&
                k.op==(gate?Op::GateUp:Op::Down) &&
                (c.impl==(gate?Kernel::LocalGate:Kernel::LocalDown) || c.impl==(gate?Kernel::DualGate:Kernel::DualDown));
            return (c.impl==d.impl || c.impl==stream || compact) && (c.threads==64 || c.threads==128 || c.threads==256);
        }
        if(k.matrix_rows(c.impl))return c.threads==64 || c.threads==128 || c.threads==256;
        if(c.impl==Kernel::AotRow || c.impl==Kernel::AotPair)
            return k.binary_router() && (c.threads==64 || c.threads==128 || c.threads==256);
        if(d.impl==Kernel::Warp || d.impl==Kernel::WarpPair)
            return c.impl==d.impl || c.impl==Kernel::Warp || c.impl==Kernel::WarpStreamPtx;
        return d.impl==c.impl && d.threads==c.threads;
    }
public:
    // This set is shared by GGUF and tensor layouts. Keep only executable
    // implementations. A paired projection already shares both inputs and
    // has a single reduction loop, regardless of the vector unroll choice.
    static std::vector<Choice> variants(const Key &key,std::initializer_list<Kernel> types,
                                        std::initializer_list<int> sizes={64,128,256}){
        std::vector<Choice> out;
        const auto scratch=lookup(key).scratch;
        for(auto impl:types)for(int threads:sizes){
            Choice c{impl,threads,scratch};
            if(legal(key,c))out.push_back(c);
        }
        return out;
    }
    Registry()=default;
    explicit Registry(std::string domain):scope(std::move(domain)){
        if(scope.empty() || scope.find_first_of(" \t\r\n")!=std::string::npos)
            throw std::invalid_argument("invalid tuning domain");
    }
    void load(const std::string &path){
        std::ifstream in(path);
        Record r;int id;
        while(in>>r.key>>id>>r.threads>>r.us)
            if(id>0 && id<int(Kernel::Count) && r.us>0 && std::isfinite(r.us)){
                r.kernel=Kernel(id); rows.push_back(r);
            }
        if(!in.eof() && in.is_open())throw std::runtime_error("invalid registry");
    }
    bool measured(const Key &shape)const{
        const auto key=identity(shape);
        for(const auto &row:rows)if(row.key==key && legal(shape,{row.kernel,row.threads,0}))return true;
        return false;
    }
    void add(const Key &shape,Choice c,double us){
        if(!legal(shape,c) || !(us>0 && std::isfinite(us)))throw std::invalid_argument("unverified variant");
        rows.push_back({identity(shape),c.impl,c.threads,us});
    }
    void save(const std::string &path) const {
        auto tmp=path+".tmp";
        std::ofstream f(tmp,std::ios::trunc);
        f.precision(12);
        for(auto &row:rows)f<<row.key<<' '<<int(row.kernel)<<' '<<row.threads<<' '<<row.us<<'\n';
        f.close();
        if(!f || std::rename(tmp.c_str(),path.c_str()))throw std::runtime_error("registry write failed");
    }
    // The GEMV plan uses a row throughput prior. An expert-bank split
    // can change with KV capacity, even when the device set, order, CUDA
    // domain, model, tensor type and shape of every dense panel match.
    // This only relaxes the bank geometry for predicting throughput.
    // Never add these rates to rows, measured(), bind() or save().
    void panel_history(const std::string &path){
        Registry costs;
        std::ifstream f(path);
        if(!f)throw std::runtime_error("cannot open panel timing prior");
        costs.load(path);
        priors=std::move(costs.rows);
    }
    // One planning search, over an immutable snapshot of this registry.
    // Exact and same-set matches still take priority. Only a shape with
    // no such prefix in either input can use a single-device estimate.
    struct PanelCache {
        using Query=std::tuple<std::string,std::string,std::string,int>;
        std::set<std::string> sets;
        std::map<Query,std::pair<double,int>> single;
        bool initialized=false;
        size_t hits=0,lookups=0;
    };
    double panel_rate(Key shape,int max_rows,int *measurements,int *reused,bool subsets=false,
                      const std::string *planning_domain=nullptr,PanelCache *cache=nullptr)const{
        if(shape.op!=Op::Gemv || shape.binding_device<0 || (!planning_domain && scope.empty()))return 0;
        // An alternate domain is legal only for the read-only cost estimate;
        // it cannot change how bind(), add(), or measured() match a kernel.
        const auto sample=planning_domain?"pascal-v2/"+*planning_domain+"/"+shape.identity():identity(shape);
        const auto model=sample.rfind("/p60-v1/");
        if(model==std::string::npos)return 0;
        const auto start=sample.find(".b",sample.find(".d",sample.find(".moe")));
        if(start==std::string::npos || start>=model)return 0;
        auto end_banks=[](const std::string &s,size_t i){
            // Each entry has exactly three decimal fields. Preserve any
            // following driver or compiled kernel identity.
            while(s.compare(i,2,".b")==0){
                i+=2;
                for(int n=0;n<3;++n){
                    const auto digits=s.find_first_not_of("0123456789",i);
                    if(digits==i || digits==std::string::npos)return std::string::npos;
                    i=digits;
                    if(n!=2 && s[i++]!='-')return std::string::npos;
                }
            }
            return i;
        };
        const auto tail=end_banks(sample,start);
        if(tail==std::string::npos || tail>model)return 0;
        const std::string type=sample.substr(tail,model+1-tail);
        std::map<std::pair<int,int>,double> speeds;
        // Only the kernel duration may follow the same physical card
        // to a new subset. Do not import the former bridge estimate, bank
        // assignment or selected kernel. Keep the producing ABI, model,
        // card ordinal, PCI identity, compute capability and op signature.
        const auto target=".d"+std::to_string(shape.binding_device)+"-";
        auto single=[&](const std::string &s,size_t banks){
            const auto owner=s.find(".o"),policy=s.find(".r",owner);
            const auto first=s.find(".d",s.find(".moe"));
            const auto card=s.find(target,first);
            if(!(owner<policy && policy<first && first<=card && card<banks))return std::string{};
            const auto end=std::min(banks,s.find(".d",card+2));
            return s.substr(0,owner)+s.substr(policy,first-policy)+s.substr(card,end-card);
        };
        const auto fingerprint=subsets?single(sample,start):std::string{};
        PanelCache::Query query;
        bool individual=false;
        if(cache && planning_domain && !fingerprint.empty()){
            ++cache->lookups;
            if(!cache->initialized){
                for(const auto *data:{&rows,&priors})for(const auto &entry:*data){
                    auto k=entry.key.find(".b",entry.key.find(".d",entry.key.find(".moe")));
                    if(k!=std::string::npos)cache->sets.emplace(entry.key.substr(0,k));
                }
                cache->initialized=true;
            }
            individual=!cache->sets.count(sample.substr(0,start));
            if(individual){
                query={fingerprint,type,shape.identity(),max_rows};
                const auto found=cache->single.find(query);
                if(found!=cache->single.end()){
                    ++cache->hits;
                    *measurements+=found->second.second;
                    *reused+=found->second.second;
                    return found->second.first;
                }
            }
        }
        auto collect=[&](const std::vector<Record> &saved,bool exact,bool anyset=false){
            for(const auto &r:saved){
                auto first_bank=start;
                if(anyset){
                    first_bank=r.key.find(".b",r.key.find(".d",r.key.find(".moe")));
                    if(first_bank==std::string::npos || fingerprint.empty() ||
                       single(r.key,first_bank)!=fingerprint)continue;
                }else if(r.key.compare(0,start,sample,0,start) || r.key.compare(start,2,".b"))continue;
                const auto suffix=end_banks(r.key,first_bank);
                if(suffix==std::string::npos || r.key.compare(suffix,type.size(),type))continue;
                const auto op=suffix+type.size();
                if(exact && (op!=model+1 || r.key.compare(0,op,sample,0,op)))continue;
                int cc=0,h=0,nr=0,parts=0;
                const auto end=r.key.rfind("/d");
                if(end==std::string::npos || !end || end<=op)continue;
                const auto split=r.key.rfind('/',end-1);
                if(split==std::string::npos ||
                   std::sscanf(r.key.c_str()+op,"p60-v1/0/%d/%d/%d/",&cc,&h,&nr)!=3 ||
                   cc!=shape.cc || h!=shape.columns ||
                   std::sscanf(r.key.c_str()+split+1,"%d",&parts)!=1 ||
                   nr<128 || nr>max_rows || (nr&3) || parts<2)continue;
                shape.rows=nr;shape.shards=parts;
                if(r.key.compare(op,std::string::npos,shape.identity()) ||
                   !legal(shape,{r.kernel,r.threads,0}))continue;
                auto &rate=speeds[{nr,parts}];
                rate=std::max(rate,nr/r.us);
            }
        };
        if(!individual)collect(rows,true);
        if(speeds.empty()){
            if(!individual){
                collect(rows,false);
                if(speeds.empty())collect(priors,false);
            }
            if(subsets && speeds.empty()){
                collect(rows,false,true);
                if(speeds.empty())collect(priors,false,true);
            }
            *reused+=int(speeds.size());
        }
        if(speeds.empty()){
            if(individual)cache->single.emplace(std::move(query),std::make_pair(0.,0));
            return 0;
        }
        *measurements+=int(speeds.size());
        std::vector<double> v;
        for(auto &r:speeds)v.push_back(r.second);
        std::sort(v.begin(),v.end());
        const double result=0.5*(v[(v.size()-1)/2]+v[v.size()/2]);
        if(individual)cache->single.emplace(std::move(query),std::make_pair(result,int(speeds.size())));
        return result;
    }
    double measured_us(const Key &shape) const {
        const auto key=identity(shape);
        double best=std::numeric_limits<double>::infinity();
        for(const auto &row:rows)
            if(row.key==key && legal(shape,{row.kernel,row.threads,0}))best=std::min(best,row.us);
        return best;
    }
    Choice bind(const Key &shape) const {
        auto d=lookup(shape);
        if(rows.empty())return d;
        const std::string key=identity(shape);
        double best=std::numeric_limits<double>::infinity();
        for(auto &row:rows)if(row.key==key && row.us<best){
            Choice candidate{row.kernel,row.threads,d.scratch};
            if(legal(shape,candidate)){best=row.us;d=candidate;}
        }
        return d;
    }
};
} // namespace p60
