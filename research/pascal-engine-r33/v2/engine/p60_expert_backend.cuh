#pragma once
#include "p60_moe_plan.cuh"
#include "p60_prompt_gate.cuh"
#include "p60_legacy_branches.cuh"
#include "p60_bias_projection.cuh"

namespace p60 { namespace moe {
// Physical expert operands are resolved from the same IDs that drive the
// dependency graph. Captured code and tuning therefore cannot silently use
// an alternative pointer binding. No model name or file reader is needed.
struct BoundExpert {
    Key key;
    int h,k,device,bank_index;
    Act activation;
    void *in[5]{},*out[3]{};
    Routed shifted{};
    template<class T>static T *ptr(void *p){return static_cast<T*>(p);}
    static BoundExpert bind(const Program &p,const LayerSpec &m,const Key &key,int d,int bank,
            const std::vector<int> &src,const std::vector<int> &dst,RowRange experts={},size_t rank_at=0){
        const bool gate=key.op==Op::SharedRouted && (key.semantics&4u);
        require(gate?(src.size()==5 && dst.size()==3):
                (!src.empty() && src.size()<=4 && !dst.empty() && dst.size()<=2),"expert operands");
        BoundExpert op{key,m.hidden,m.route.k,d,bank,m.activation};
        for(size_t i=0;i<src.size();++i)op.in[i]=p.buffers.at(src[i]).address;
        for(size_t i=0;i<dst.size();++i)op.out[i]=p.buffers.at(dst[i]).address;
        if(key.op==Op::Down && key.sum==Sum::SharedTree && key.layout==Layout::Row && key.semantics==1)
            require(src.size()==2 && p.buffers.at(src[1]).bytes>=6ull*key.columns,"invalid shared packet extent");
        if(m.activation!=Act::ShiftedGLU)return op;
        auto &b=op.shifted;
        const size_t index=key.op==Op::Reduce?0:2;
        require(experts.size>0 && op.k==4 && index<src.size() &&
                rank_at+sizeof(Rank)*op.k<=p.buffers.at(src[index]).bytes,"expert rank span");
        b.rank=reinterpret_cast<const Rank*>(ptr<char>(op.in[index])+rank_at);
        b.h=m.hidden;b.first=experts.start;b.count=experts.size;
        if(key.op==Op::GateUp){
            b.gate_up=ptr<half>(op.in[0]);b.input=ptr<float>(op.in[1]);b.gate_bias=ptr<float>(op.in[3]);
            b.hidden=ptr<float>(op.out[0]);b.width=key.rows;
            b.alpha=m.gate.alpha;b.limit=m.gate.limit;b.offset=m.gate.offset;
        }else if(key.op==Op::Down){
            b.down=ptr<half>(op.in[0]);b.hidden=ptr<float>(op.in[1]);b.down_bias=ptr<float>(op.in[3]);
            b.width=key.columns;
            if(key.semantics&16u)b.out=ptr<float>(op.out[0]);else b.projected=ptr<float>(op.out[0]);
        }else{
            require(key.op==Op::Reduce,"unsupported biased expert operation");
            b.projected=ptr<float>(op.in[1]);b.out=ptr<float>(op.out[0]);
        }
        return op;
    }
    void run(Choice chosen,cudaStream_t s)const{
        const auto &z=key;
        if(activation==Act::ShiftedGLU){
            if(z.op==Op::Reduce)weighted<<<div_up(h,256),256,0,s>>>(shifted);
            else if(z.op==Op::Down && (z.semantics&16u))merge_down(shifted,chosen,s);
            else experts(shifted,z.op,chosen,s,z.op==Op::GateUp && (z.semantics&8u));
            return;
        }
        auto &a=in;auto &b=out;
        switch(z.op){
        case Op::SharedRouted:
            GateGroup::issue(device,(z.semantics&3u)==2,ptr<half2>(a[0]),ptr<half>(a[1]),ptr<float2>(a[2]),ptr<Rank>(a[3]),
                                  ptr<float>(b[0]),ptr<half>(b[1]),s,{ptr<float2>(a[4]),ptr<float>(b[2])},(z.semantics&8u)!=0);
            break;
        case Op::Shared:case Op::GateUp:{
            const int width=z.rows,t=chosen.threads;
            const bool single=z.op==Op::Shared;
            dim3 blocks(div_up(width,t/32),single?1:k);
            if(chosen.impl==Kernel::PromptWarp){
                fast::prompt_warp<><<<blocks,t,0,s>>>(ptr<half>(a[0]),ptr<float2>(a[1]),ptr<Rank>(a[2]),
                    device,ptr<half>(b[0]));
                break;
            }
            if(chosen.impl==Kernel::PromptPairs){
                if(single)fast::prompt_gate<true><<<width,t,0,s>>>(ptr<half>(a[0]),ptr<float2>(a[1]),
                                                                    nullptr,device,ptr<void>(b[0]));
                else fast::prompt_gate<false><<<dim3(width,k),t,0,s>>>(ptr<half>(a[0]),ptr<float2>(a[1]),
                                                                    ptr<Rank>(a[2]),device,ptr<void>(b[0]));
                break;
            }
            if(chosen.impl==Kernel::SharedPairs){
                auto gate=ptr<half2>(a[0]);
                fast::gate_up_adjacent<2048><<<256,128,0,s>>>(gate+2048*512/2,gate,ptr<float2>(a[1]),
                                                            ptr<float>(b[0]),Act::Silu,0.f);
                break;
            }
            if(chosen.impl==Kernel::ExpertCacheL2 || chosen.impl==Kernel::ExpertStream){
                auto kernel=chosen.impl==Kernel::ExpertCacheL2?bank::active_gates<2,2048,512,8,1>:
                                                              bank::active_gates<2,2048,512,8,2>;
                kernel<<<dim3(512*32/t,2),t,0,s>>>(ptr<half>(a[0]),ptr<float2>(a[1]),ptr<Rank>(a[2]),
                                             device,ptr<half>(b[0]),activation);
                break;
            }
            if(chosen.impl==Kernel::ActiveGate || chosen.impl==Kernel::ActivePairGate){
                auto emit_gate=[&](auto step){
                    constexpr int split=decltype(step)::value;
                    bank::active_gates<split,2048,512,8><<<dim3(512*32/t,split),t,0,s>>>(
                        ptr<half>(a[0]),ptr<float2>(a[1]),ptr<Rank>(a[2]),device,ptr<half>(b[0]),activation);
                };
                if(chosen.impl==Kernel::ActiveGate)emit_gate(std::integral_constant<int,1>{});
                else emit_gate(std::integral_constant<int,2>{});
                break;
            }
            if(chosen.impl==Kernel::BankGate){
                bank::gated_rows<2048,512><<<blocks,t,0,s>>>(ptr<half>(a[0]),ptr<float2>(a[1]),
                    ptr<Rank>(a[2]),device,ptr<half>(b[0]),activation,0.f);
                break;
            }
            if(chosen.impl==Kernel::LocalGate){
                blocks.y=1;
                kernels::local_gate_up<1><<<blocks,t,0,s>>>(ptr<half>(a[0]),ptr<float>(a[1]),ptr<Rank>(a[2]),
                        device,h,width,ptr<float>(b[0]),activation,k);
                break;
            }
            if(chosen.impl==Kernel::DualGate){
                blocks.y=2;
                kernels::local_gate_up<2><<<blocks,t,0,s>>>(ptr<half>(a[0]),ptr<float>(a[1]),ptr<Rank>(a[2]),
                        device,h,width,ptr<float>(b[0]),activation,k);
                break;
            }
            if(chosen.impl==Kernel::PackedGatePtx){
                if(single)kernels::gate_up<true,true><<<blocks,t,0,s>>>(ptr<half>(a[0]),ptr<float>(a[1]),nullptr,
                                                               device,h,width,ptr<float>(b[0]),activation);
                else kernels::gate_up<false,true><<<blocks,t,0,s>>>(ptr<half>(a[0]),ptr<float>(a[1]),ptr<Rank>(a[2]),
                                                               device,h,width,ptr<float>(b[0]),activation);
            }else{
                if(single)kernels::gate_up<true><<<blocks,t,0,s>>>(ptr<half>(a[0]),ptr<float>(a[1]),nullptr,
                                                               device,h,width,ptr<float>(b[0]),activation);
                else kernels::gate_up<false><<<blocks,t,0,s>>>(ptr<half>(a[0]),ptr<float>(a[1]),ptr<Rank>(a[2]),
                                                               device,h,width,ptr<float>(b[0]),activation);
            }
            break;
        }
        case Op::Down:{
            const bool single=bank_index<0;
            const int t=chosen.threads;
            dim3 blocks(div_up(h,t/32),single?1:k);
            if(chosen.impl==Kernel::RoutedTail){
                fast::shared_tail<512,half2><<<dim3(512,k),128,0,s>>>(ptr<uint4>(a[0]),ptr<half2>(a[1]),
                                                                    ptr<float>(b[0]),ptr<Rank>(a[2]),device);
                break;
            }
            if(chosen.impl==Kernel::SharedPacket){
                fast::shared_packet_rows<<<512,128,0,s>>>(ptr<uint4>(a[0])+2*(2048*512/8),
                    reinterpret_cast<uint4*>(ptr<float>(a[1])+512),ptr<float>(b[0]));
                break;
            }
            if(chosen.impl==Kernel::SharedTail){
                fast::shared_tail<512><<<512,128,0,s>>>(ptr<uint4>(a[0])+2*(2048*512/8),
                                                        ptr<float2>(a[1]),ptr<float>(b[0]));
                break;
            }
            if(chosen.impl==Kernel::ReplyPair){
                bank::active_reply_pair<2048,512,8><<<dim3(2048*4/t,2),t,0,s>>>(
                    ptr<half>(a[0]),ptr<half>(a[1]),ptr<Rank>(a[2]),device,ptr<float>(b[0]));
                break;
            }
            if(chosen.impl==Kernel::ActiveDown || chosen.impl==Kernel::ActivePairDown){
                auto emit_down=[&](auto step){
                    constexpr int split=decltype(step)::value;
                    bank::active_rows<split,2048,512,8><<<dim3(2048*8/t,split),t,0,s>>>(
                        ptr<half>(a[0]),ptr<half>(a[1]),ptr<Rank>(a[2]),device,ptr<float>(b[0]));
                };
                if(chosen.impl==Kernel::ActiveDown)emit_down(std::integral_constant<int,1>{});
                else emit_down(std::integral_constant<int,2>{});
                break;
            }
            if(chosen.impl==Kernel::BankDown){
                bank::slot_rows<2048,512,8><<<1024,t,0,s>>>(ptr<half>(a[0]),ptr<half>(a[1]),
                    ptr<Rank>(a[2]),device,ptr<float>(b[0]));
                break;
            }
            if(chosen.impl==Kernel::LocalDown){
                blocks.y=1;
                kernels::local_down<1><<<blocks,t,0,s>>>(ptr<half>(a[0]),ptr<float>(a[1]),ptr<Rank>(a[2]),
                        device,h,z.columns,ptr<float>(b[0]),k);
                break;
            }
            if(chosen.impl==Kernel::DualDown){
                blocks.y=2;
                kernels::local_down<2><<<blocks,t,0,s>>>(ptr<half>(a[0]),ptr<float>(a[1]),ptr<Rank>(a[2]),
                        device,h,z.columns,ptr<float>(b[0]),k);
                break;
            }
            if(chosen.impl==Kernel::PackedDownPtx){
                if(single)kernels::down<true,true><<<blocks,t,0,s>>>(ptr<half>(a[0]),ptr<float>(a[1]),nullptr,device,h,z.columns,ptr<float>(b[0]));
                else kernels::down<false,true><<<blocks,t,0,s>>>(ptr<half>(a[0]),ptr<float>(a[1]),ptr<Rank>(a[2]),device,h,z.columns,ptr<float>(b[0]));
            }else{
                if(single)kernels::down<true><<<blocks,t,0,s>>>(ptr<half>(a[0]),ptr<float>(a[1]),nullptr,device,h,z.columns,ptr<float>(b[0]));
                else kernels::down<false><<<blocks,t,0,s>>>(ptr<half>(a[0]),ptr<float>(a[1]),ptr<Rank>(a[2]),device,h,z.columns,ptr<float>(b[0]));
            }
            break;
        }
        default:throw std::logic_error("unsupported expert operation");
        }
    }
};
}} // namespace p60::moe
