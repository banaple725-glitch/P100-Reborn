#pragma once
#include "p60_grouped_view.hpp"
#include "p60_runtime.cuh"
#include "p60_host_input.cuh"
#include "p60_affinity.hpp"
#include "p60_aot.cuh"
#include "p60_parallel_graph.cuh"
#include "p60_inbox.cuh"
#include "p60_branch_plan.cuh"
#include "p60_bank_team.cuh"
#include "p60_legacy_branches.cuh"
#include "p60_router_columns.cuh"
#include "p60_dense_feed.cuh"
#include "p60_gemm.cuh"
namespace p60 {
// Executed once per bank at initialization, so a loader can stream its tensor mapping
// directly into one GPU allocation. These callbacks never appear on the decode path.
struct Source {
    const half *router=nullptr;
    const float *selection_bias=nullptr;
    const half *shared=nullptr,*shared_gate=nullptr;
    std::function<void(const Bank&,Storage&)> fill;
    const float *router_f32=nullptr,*shared_gate_f32=nullptr;
    std::function<void(const Bank&,Storage&,const std::vector<int>&)> fill_indexed;
    FeedKind kind=FeedKind::Routed;
    std::function<void(Storage&)> fill_fixed;
    FeedSpec feed(const LayerSpec &m)const{
        if(kind==FeedKind::Routed)return FeedSpec::routed(m);
        require(!m.route.k && !m.route.experts && !m.shared_width && !m.shared_sigmoid,"dense/routing mismatch");
        return FeedSpec::dense(m.hidden,m.intermediate,m.activation,kind==FeedKind::Gated,WeightEncoding::F16);
    }
};
enum class ReturnPolicy { Individual, RankedCopy, RankedView };
struct LayoutPlan {
    bool ranked=false,direct=false;
    Placement placement;
    p60::placement::ExpertOrder order;
    Memory memory;
    bool rank_budget=false;
    int team_trials=0;
    double team_us=0,submit_us=0;
    uint64_t occupied(int device,int owner)const{
        const auto &v=placement.banks;
        auto b=std::find_if(v.begin(),v.end(),[=](const Bank &x){return x.device==device;});
        return (b==v.end()?0:b->bytes)+(device==owner?memory.owner:b==v.end()?0:memory.worker);
    }
    WorkspaceLayout<7> primary;
    WorkspaceLayout<3> same,other;
    uint64_t packet=0,reply=0;
};
inline LayoutPlan plan_layer(const LayerSpec &m,std::vector<Device> cards,int owner,ReturnPolicy policy=ReturnPolicy::Individual){
    m.validate();
    require(m.activation!=Act::ShiftedGLU,"interleaved biased gate requires separate bias tensors");
    auto it=std::find_if(cards.begin(),cards.end(),[&](const Device&d){return d.id==owner;});
    require(it!=cards.end() && pascal_cc(it->cc),"Pascal owner");
    for(const auto &card:cards){
        require(pascal_cc(card.cc),"unsupported worker");
        require(card.cc==60 || (!m.packed_routed && !m.native_branches),
                "GP100 native arithmetic cannot run on this layout");
    }
    LayoutPlan x;
    require(policy==ReturnPolicy::Individual || policy==ReturnPolicy::RankedCopy || policy==ReturnPolicy::RankedView,"unknown exchange policy");
    // Require separate 128-byte-aligned rank rows for independent CPU writers.
    x.ranked=policy!=ReturnPolicy::Individual && (m.hidden%32)==0 && cards.size()>1;
    if(policy==ReturnPolicy::RankedView){
        require(x.ranked && m.route.k==8,"mapped reduction requires eight ranks, multiple cards and rows aligned to 128 bytes");
        x.direct=true;
    }
    const uint64_t h=m.hidden,e=m.route.experts,k=m.route.k;
    x.packet=sizeof(Rank)*k+4*h;
    x.reply=4*h*k;
    const uint64_t maps=sizeof(Slot)*e+sizeof(kernels::Reply)*cards.size();
    const uint64_t shared_bytes=(m.native_branches && std::getenv("P60_SHARE_PACKET")?6ull:4ull)*m.shared_width;
    const uint64_t gate=m.shared_width?(m.bank_bytes(m.shared_width)+shared_bytes+4*h+
                              (m.shared_sigmoid?m.item(m.shared_gate)*h+4:0)):0;
    const uint64_t temp=(m.packed_routed?2u:4u)*k*m.intermediate;
    x.primary.pack({4*h,e*sizeof(float),shared_bytes,m.shared_width?4*h:0,
                    x.ranked && !x.direct?x.reply:0,x.packet,m.shared_sigmoid?4u:0u});
    x.same.pack({temp,x.reply,0});
    x.other.pack({temp,x.ranked?0:x.reply,x.packet});
    x.memory.owner=x.primary.padding()+x.same.padding()+x.packet+4*h+e*(m.item(m.router)*h+4+(m.route.selection_bias?4:0))+maps+gate+
        x.reply*(x.direct?1:x.ranked?2:cards.size())+temp;
    x.memory.worker=x.other.bytes;
    require(it->remaining()>=x.memory.owner,"insufficient memory for owner graph");
    it->reserved+=x.memory.owner;
    for(auto &card:cards)if(card.id!=owner){
        if(card.remaining()>=x.memory.worker)card.reserved+=x.memory.worker;
        else card.reserved=card.free;
    }
    x.placement=distribute(cards,owner,m.hidden,m.intermediate,m.route.experts,m.route.k,0,sizeof(Rank),x.ranked,x.direct,
                           m.shared_width?m.bank_bytes(m.shared_width):0);
    for(auto &bank:x.placement.banks)if(bank.device!=owner)x.memory.pinned+=x.reply;
    if(!x.memory.pinned)x.ranked=x.direct=false;
    if(x.memory.pinned)x.memory.pinned=x.packet+(x.ranked?x.reply:x.memory.pinned);
    return x;
}
inline LayoutPlan committed_layer(const LayerSpec &m,const std::vector<Device> &cards,int owner,ReturnPolicy policy){
    auto home=std::find_if(cards.begin(),cards.end(),[&](const auto &d){return d.id==owner;});
    require(home!=cards.end(),"expert owner missing");
    const auto &route=m.route;
    return placement::BankPrice(route.experts,route.k,policy!=ReturnPolicy::Individual &&
            route.group==Group::Disabled,home->launch_us).choose(cards,owner,[&](const std::vector<Device> &team){
        return plan_layer(m,team,owner,policy);
    });
}
inline LayoutPlan fixed_layout(const FeedSpec &f){
    require(!f.routed(),"fixed layout");
    LayoutPlan x;
    const auto &m=f.matrix;
    x.primary.pack({f.resident_matrices(),m.page(),4ull*m.intermediate,m.page(),0,0,0});
    x.memory.owner=x.primary.bytes;
    return x;
}
inline LayoutPlan place_experts(const LayerSpec &m,const std::vector<Device> &cards,int owner,
                                ReturnPolicy policy,const Source &src){
    if(src.kind!=FeedKind::Routed)return fixed_layout(src.feed(m));
    auto plan=committed_layer(m,cards,owner,policy);
    if(!std::getenv("P60_SPREAD_EXPERTS") || plan.placement.banks.size()<2)return plan;
    require(src.fill_indexed && bool(src.router_f32 || src.router),"expert layout needs indexed weights");
    plan.order=placement::spread_rows(m.route.experts,m.hidden,plan.placement.banks,[&](size_t pos){
        return src.router_f32?src.router_f32[pos]:__half2float(src.router[pos]);
    });
    if(!plan.order.logical.empty()){
        auto &slots=plan.placement.address;
        const auto original=slots;
        for(size_t pos=0;pos<slots.size();++pos)slots.at(plan.order.logical.at(pos))=original[pos];
    }
    return plan;
}
class ExpertExecutor {
    friend struct ExpertCalibration;
    friend class DecoderBlock;
    struct Part {
        Bank bank;
        Storage workspace,parameters,packet,temp,response,host,arrival;
        std::unique_ptr<Lane> compute,upload;
        Graph graph,ingest;
        int weights=-1,ranks=-1,x=-1,page=-1,scratch=-1,send=-1,pinned=-1,receive=-1;
        int segment=-1,copy=-1;
        Part(Bank b):bank(b){}
    };
    const LayerSpec m;
    const int owner;
    const FeedKind family;
    const LayoutPlan layout;
    std::unique_ptr<dense::FixedFeed> fixed;
    const std::vector<Device> physical;
    DecoderStreams *const stream_pool;
    const RouterBinary *binary;
    std::vector<std::pair<int,int>> targets;
    Key key(Op op,int cols,int rows,int banks=1,int device=-1)const{
        auto k=m.key(op,cols,rows,banks);
        for(auto t:targets)if((device<0?owner:device)==t.first){k.cc=t.second;return k;}
        throw std::logic_error("unbound Pascal device");
    }
    const bool capture;
    const EventPolicy events;
    const bool graph_wait=events.wait,signal=events.signal;
    const int h,i,k,e;
    const size_t rank_bytes;
    Program p;
    Lane main;
    Storage workspace,packet,pinned,projection,correction,logits,map,table,out;
    Storage shared,shared_act,shared_result,gate,mask;
    std::vector<std::unique_ptr<Part>> parts;
    std::vector<Part*> remote;
    placement::Fanout return_order;
    placement::ArrivalOrder arrival;
    std::vector<Part*> completion;
    const placement::ForkOrder expert_order{"moe"};
    Part *local=nullptr;
    Graph route,local_compute,finish;
    bool reused_selector=false;
    std::vector<std::unique_ptr<Graph>> prompt;
    // Only the selected card writes rank r, to [r*h,(r+1)*h). The owner
    // waits on every writer before its one H2D. There is no atomic float sum.
    Storage cpu_rows,remote_rows;
    std::unique_ptr<Lane> collect;
    Graph returned;
    ParallelGraph banks;
    const bool map_input=std::getenv("P60_MAP_EXPERT_INPUT")!=nullptr;
    const bool group_banks=std::getenv("P60_BANK_GRAPH")!=nullptr;
    int inbox=-1,ready_rows=-1;
    const int count;
    int input=-1,ranks=-1,device_packet=-1,host_packet=-1,shared_out=-1,modulator=-1,reply_list=-1,result=-1;
    int reg(Storage &b,Dynamic dynamic,const char *name,bool stable=false){
        return p.buffer(b.d,b.bytes,b.p,dynamic,name,stable);
    }
    template<class T>T *ptr(int id){return (T*)p.buffers[id].address;}
    void emit(const Node&n,cudaStream_t s){
        if(fixed){fixed->issue(p,n,s);return;}
        auto &a=n.input;
        auto &b=n.output;
        auto &z=n.key;
        switch(z.op){
        case Op::Logits:case Op::Gemv:
            if(n.chosen.impl==Kernel::AotRow || n.chosen.impl==Kernel::AotPair){
                require(binary,"selected cubin is absent");
                binary->issue(z,n.chosen,ptr<float>(a[0]),ptr<float>(a[1]),ptr<float>(b[0]),s);
                break;
            }
            if(n.chosen.impl==Kernel::RouteColumns || n.chosen.impl==Kernel::RouteStream){
                fast::launch_columns(n.chosen,ptr<float>(a[0]),ptr<float>(a[1]),ptr<float>(b[0]),s);
                break;
            }
            if(n.chosen.impl==Kernel::Logit256){
                fast::original_logits<2048><<<z.rows,256,0,s>>>(ptr<float2>(a[0]),ptr<float2>(a[1]),ptr<float>(b[0]));
                break;
            }
            if(z.weights==Scalar::F32)gemv(z,n.chosen,ptr<float>(a[0]),ptr<float>(a[1]),ptr<float>(b[0]),s);
            else gemv(z,n.chosen,ptr<half>(a[0]),ptr<float>(a[1]),ptr<float>(b[0]),s);
            break;
        case Op::Route:
            if(n.chosen.impl==Kernel::RankPublish || n.chosen.impl==Kernel::RankBound){
                auto publish=n.chosen.impl==Kernel::RankBound?bank::publish_route<true>:bank::publish_route<false>;
                publish<<<1,n.chosen.threads,0,s>>>(ptr<float>(a[0]),ptr<Slot>(a[1]),
                        ptr<float4>(a[2]),ptr<Rank>(b[0]),ptr<uint4>(b[2]),h/4,
                        m.route.clamp,m.route.scale,m.route.denominator_bias);
                break;
            }
            moe::Router::launch(n.chosen,m.route,ptr<float>(a[0]),static_cast<const float*>(correction.p),
                                ptr<Slot>(a[1]),ptr<Rank>(b[0]),s);
            break;
        case Op::TransferIn:case Op::TransferOut:
            if(n.chosen.impl==Kernel::MappedWords){
                relay::HostInput::copy(ptr<void>(a[0]),ptr<void>(b[0]),z.columns,n.chosen.threads,s);
                break;
            }
            check(cudaMemcpyAsync(ptr<void>(b[0]),ptr<void>(a[0]),p.buffers[b[0]].bytes,
                  z.op==Op::TransferIn?cudaMemcpyHostToDevice:cudaMemcpyDeviceToHost,s));break;
        case Op::SharedRouted:case Op::Shared:case Op::GateUp:case Op::Down:
            moe::BoundExpert::bind(p,m,z,n.device,n.bank,a,b).run(n.chosen,s);
            break;
        case Op::Reduce:
            if(n.chosen.impl==Kernel::ReadRanks || n.chosen.impl==Kernel::ReadFma){
                const auto *rows=local?ptr<float>(local->send):nullptr;
                auto read=[&](auto weighted){
                    bank::receive_eight<decltype(weighted)::value><<<div_up(h,n.chosen.threads),n.chosen.threads,0,s>>>(
                        ptr<Rank>(ranks),h,owner,rows,ptr<float>(ready_rows),
                        static_cast<float*>(shared_result.p),static_cast<float*>(mask.p),ptr<float>(result));
                };
                if(n.chosen.impl==Kernel::ReadFma)read(std::true_type{});else read(std::false_type{});
                break;
            }
            if(n.chosen.impl==Kernel::RankFma){
                bank::reduce_slots<8><<<div_up(h,n.chosen.threads),n.chosen.threads,0,s>>>(ptr<kernels::Reply>(reply_list),
                    count,ptr<Rank>(ranks),h,static_cast<float*>(shared_result.p),static_cast<float*>(mask.p),ptr<float>(result));
                break;
            }
            kernels::ordered<<<div_up(h,n.chosen.threads),n.chosen.threads,0,s>>>(ptr<kernels::Reply>(reply_list),count,ptr<Rank>(ranks),
                k,h,static_cast<float*>(shared_result.p),static_cast<float*>(mask.p),ptr<float>(result));
            break;
        default:throw std::logic_error("unexpected node in expert segment");
        }
        check(cudaPeekAtLastError());
    }
    int copy(int seg,int src,int dst,int part,int after=-1){
        const auto &a=p.buffers[src],&b=p.buffers[dst];
        require((a.device<0)!=(b.device<0) && a.bytes==b.bytes && a.bytes<INT_MAX,"CPU bridge bytes");
        auto shape=key(a.device<0?Op::TransferIn:Op::TransferOut,int(a.bytes),1,count,p.segments.at(seg).device);
        shape.layout=Layout::MappedPacket;
        if(map_input && src==host_packet){
            const int d=p.segments.at(seg).device;
            check(cudaSetDevice(d));
            void *view=nullptr;
            check(cudaHostGetDevicePointer(&view,a.address,0));
            const auto job=relay::HostInput::bind(shape,view,b.address);
            const int reader=p.map_cpu(d,src,view);
            return p.add(seg,job.shape,job.code,{reader},{dst},part);
        }
        return p.add(seg,shape,lookup(shape),{src},{dst},part,after<0?std::vector<int>{}:std::vector<int>{after});
    }
    void buffer_part(Part &part,const Source &source,DecoderStreams *pool){
        const auto &bank=part.bank;
        const int d=bank.device;
        part.parameters.reserve(d,bank.bytes);
        if(layout.order.logical.empty())source.fill(bank,part.parameters);
        else source.fill_indexed(bank,part.parameters,layout.order.logical);
        part.weights=reg(part.parameters,Dynamic::None,"expert_weights",true);
        part.workspace.materialize(d,d==owner?layout.same:layout.other,
                                    {&part.temp,&part.response,&part.packet});
        part.scratch=reg(part.temp,Dynamic::Ranks,"gated");
        if(layout.ranked && d!=owner){
            check(cudaSetDevice(d));
            void *view=nullptr;
            check(cudaHostGetDevicePointer(&view,cpu_rows.p,0));
            part.send=p.map_cpu(d,inbox,view);
        }else{
            check(cudaMemset(part.response.p,0,part.response.bytes));
            part.send=reg(part.response,Dynamic::Ranks,"partial_rows");
        }
        if(d==owner){
            local=&part;
            part.x=input;part.ranks=ranks;part.receive=part.send;return;
        }
        part.compute.reset(new Lane(d,pool));
        part.page=reg(part.packet,Dynamic::Ranks,"request");
        part.ranks=p.buffer(d,rank_bytes,part.packet.p,Dynamic::Ranks,"request.ranks");
        part.x=p.buffer(d,m.page(),part.packet.get<float>(rank_bytes),Dynamic::Token,"request.x");
        if(layout.ranked){
            part.pinned=inbox;part.receive=ready_rows;
            remote.push_back(&part);return;
        }
        part.upload.reset(new Lane(owner,pool,d));
        part.host.reserve(-1,layout.reply);
        part.pinned=reg(part.host,Dynamic::Ranks,"cpu.reply");
        part.arrival.reserve(owner,layout.reply);
        part.receive=reg(part.arrival,Dynamic::Ranks,"ordered_rows");
        remote.push_back(&part);
    }
    int bind_part(Part &part,int seg,int index,const Registry &reg,bool ready=false){
        int prev=-1;
        if(part.bank.device!=owner)prev=copy(seg,host_packet,part.page,index);
        const int d=part.bank.device;
        const int cc=key(Op::GateUp,h,i,count,d).cc;
        int end=-1;
        moe::lower(m,{d,cc,count,i,moe::Result::RankRows},
                   {part.weights,part.weights,part.x,part.ranks,part.scratch,part.send},
                   [&](moe::Step step){
            if(ready && step.key.op==Op::GateUp)return;
            std::vector<int> deps;
            if(prev>=0 && step.key.op==Op::GateUp)deps.push_back(prev);
            end=p.add(seg,step.key,reg.bind(step.key),std::move(step.in),{step.out},index,std::move(deps));
        });
        if(part.bank.device!=owner && !layout.ranked)end=copy(seg,part.send,part.pinned,index);
        return end;
    }
    // Use the same two boundary segments as routed layers. The preceding
    // norm can join up/activation. Down can join the following residual.
    // A fixed layer owns no ranks, pinned pages, peer graph or router.
    void build_fixed(const Source &src,const Registry &db){
        require(bool(src.fill_fixed),"missing FFN weights");
        const auto f=src.feed(m);
        fixed=std::make_unique<dense::FixedFeed>(dense::FixedFeed::compile(f,origin_cc(),owner));
        workspace.materialize(owner,layout.primary,{&shared,&packet,&shared_act,&out,nullptr,nullptr,nullptr});
        src.fill_fixed(shared);
        const size_t per=size_t(h)*i*2;
        const bool gated=f.kind==FeedKind::Gated;
        const int up=p.buffer(owner,gated?3*per:per,shared.p,Dynamic::None,"ffn.weights",true);
        const int down=gated?-1:p.buffer(owner,per,shared.get<char>(per),Dynamic::None,"ffn.down",true);
        input=reg(packet,Dynamic::Token,"ffn.input",true);
        const int act=reg(shared_act,Dynamic::Token,"ffn.activation");
        result=reg(out,Dynamic::Token,"ffn.output",true);
        const int pre=p.segment(owner);
        fixed->lower(p,pre,db,up,input,act,result,false,down,true);
        auto issue=[this](const Node &n,cudaStream_t s){emit(n,s);};
        route.bind(p,pre,main,capture,issue);
        finish.bind(p,pre+1,main,capture,issue);
    }
    void build(const Source &src,const Registry &regis,DecoderStreams *pool){
        require(src.fill && bool(src.selection_bias)==m.route.selection_bias &&
          bool(src.shared)==bool(m.shared_width) &&
          bool(src.router)==(m.router==Scalar::F16) && bool(src.router_f32)==(m.router==Scalar::F32) &&
          bool(src.shared_gate)==(m.shared_sigmoid && m.shared_gate==Scalar::F16) &&
          bool(src.shared_gate_f32)==(m.shared_sigmoid && m.shared_gate==Scalar::F32),"source semantics");
        workspace.materialize(owner,layout.primary,
                              {&out,&logits,&shared_act,&shared_result,&remote_rows,&packet,&mask});
        device_packet=reg(packet,Dynamic::Ranks,"route_packet");
        input=p.buffer(owner,m.page(),packet.get<float>(rank_bytes),Dynamic::Token,"input",true);
        ranks=p.buffer(owner,rank_bytes,packet.p,Dynamic::Ranks,"ranks",true);
        map.reserve(owner,e*sizeof(Slot));map.put(layout.placement.address.data(),map.bytes);
        projection.reserve(owner,size_t(e)*h*m.item(m.router));
        projection.put(src.router?static_cast<const void *>(src.router):src.router_f32,projection.bytes);
        result=reg(out,Dynamic::Token,"output",true);
        if(layout.memory.pinned){
            pinned.reserve(-1,layout.packet,map_input || std::getenv("P60_PUBLISH_RANKS")!=nullptr);
            host_packet=reg(pinned,Dynamic::Ranks,"cpu.request");
        }
        if(layout.ranked){
            cpu_rows.reserve(-1,layout.reply,true);
            std::memset(cpu_rows.p,0,layout.reply);
            inbox=reg(cpu_rows,Dynamic::Ranks,"cpu.ranked_rows",true);
            if(layout.direct){
                main.select();
                void *view=nullptr;
                check(cudaHostGetDevicePointer(&view,cpu_rows.p,0));
                ready_rows=p.map_cpu(owner,inbox,view);
            }else{
                ready_rows=reg(remote_rows,Dynamic::Ranks,"received_ranks");
                collect.reset(new Lane(owner,pool,owner));
            }
        }
        if(m.route.selection_bias){
            correction.reserve(owner,e*sizeof(float));correction.put(src.selection_bias,correction.bytes);
        }
        std::vector<kernels::Reply> replies;
        for(auto &bank:layout.placement.banks){
            parts.emplace_back(new Part(bank));auto &part=*parts.back();
            buffer_part(part,src,pool);
            replies.push_back({bank.device,ptr<float>(part.receive)});
        }
        table.reserve(owner,replies.size()*sizeof(kernels::Reply));table.put(replies.data(),table.bytes);
        reply_list=reg(table,Dynamic::None,"reply_table",true);
        auto issue=[this](const Node&n,cudaStream_t s){emit(n,s);};
        const int pre=p.segment(owner);
        const int logit=reg(logits,Dynamic::Logits,"logits");
        const auto head=key(Op::Logits,h,e,count);
        p.add(pre,head,regis.bind(head),{reg(projection,Dynamic::None,"router",true),input},{logit});
        auto selector=moe::Router::compile(m,head.cc,count);
        const bool publish=host_packet>=0 && std::getenv("P60_PUBLISH_RANKS") && selector.publish(owner,h);
        reused_selector=!publish && selector.bind(regis,owner);
        std::vector<int> route_args={logit,reg(map,Dynamic::None,"location",true)};
        if(m.route.selection_bias)route_args.push_back(reg(correction,Dynamic::None,"selection_bias",true));
        std::vector<int> route_outputs={ranks,device_packet};
        if(publish){
            require(!m.route.selection_bias && pinned.bytes==rank_bytes+m.page() &&
                    !(reinterpret_cast<uintptr_t>(packet.p)&15) && !(rank_bytes%16),"rank relay operands");
            void *mapped=nullptr;
            main.select();check(cudaHostGetDevicePointer(&mapped,pinned.p,0));
            route_args.push_back(input);
            route_outputs.push_back(p.map_cpu(owner,host_packet,mapped));
        }
        const int picked=p.add(pre,selector.key,selector.code,route_args,route_outputs);
        if(host_packet>=0 && !publish)copy(pre,device_packet,host_packet,-1,picked);
        route.bind(p,pre,main,capture,issue);
        int shared_final=-1,main_part=-1;
        if(local || m.shared_width){
            bool joint=false;
            const int seg=p.segment(owner);
            if(m.shared_width){
                const int sw=m.shared_width;
                shared.reserve(owner,m.bank_bytes(sw));shared.put(src.shared,shared.bytes);
                const int sw_id=reg(shared,Dynamic::None,"shared_weights",true);
                const int sa=reg(shared_act,Dynamic::Token,"shared_intermediate");
                shared_out=reg(shared_result,Dynamic::Token,"shared_output");
                auto fixed=dense::FixedFeed::shared(m,origin_cc(),owner);
                int gate_id=-1;
                auto projection_key=key(Op::Gemv,h,1);
                if(m.shared_sigmoid){
                    gate.reserve(owner,size_t(h)*m.item(m.shared_gate));
                    gate.put(src.shared_gate?static_cast<const void *>(src.shared_gate):src.shared_gate_f32,gate.bytes);
                    gate_id=reg(gate,Dynamic::None,"shared_gate",true);
                    modulator=reg(mask,Dynamic::Token,"shared_sigmoid");
                    projection_key.weights=m.shared_gate;
                    if(m.native_branches)projection_key.sum=Sum::Projection256F32;
                }
                const bool attach=gate_id>=0 && std::getenv("P60_GATE_SCALAR") &&
                                  regis.bind(projection_key).impl==Kernel::Logit256;
                if(local)joint=moe::GateGroup::lower(p,seg,regis,fixed.first,count,m,sw_id,local->weights,
                    input,ranks,sa,local->scratch,local->bank.begin,attach?gate_id:-1,modulator);
                if(joint && std::getenv("P60_SHARE_PACKET")){
                    fixed.last.input=Scalar::F16;
                    fixed.last.semantics=1;
                }
                shared_final=fixed.lower(p,seg,regis,sw_id,input,sa,shared_out,joint);
                if(gate_id>=0 && !(joint && attach))
                    shared_final=p.add(seg,projection_key,regis.bind(projection_key),{gate_id,input},{modulator});
            }
            if(local)main_part=bind_part(*local,seg,local->bank.begin,regis,joint);
            local_compute.bind(p,seg,main,capture,issue);
        }
        std::vector<int> consume={ranks,reply_list},arrivals;
        if(shared_out>=0)consume.push_back(shared_out);
        if(modulator>=0)consume.push_back(modulator);
        for(auto &b:parts){
            auto &part=*b;
            if(part.bank.device!=owner){
                const int seg=p.segment(part.bank.device);
                int done=bind_part(part,seg,part.bank.begin,regis);
                if(layout.ranked)arrivals.push_back(done);
                part.graph.bind(p,seg,*part.compute,capture,issue,1,signal,events.ready(main));
                if(layout.ranked)continue;
                const int back=p.segment(owner);
                copy(back,part.pinned,part.receive,part.bank.begin);
                part.ingest.bind(p,back,*part.upload,capture,issue);
            }
            consume.push_back(part.receive);
        }
        if(layout.direct)consume.push_back(ready_rows);
        else if(layout.ranked){
            int back=p.segment(owner);
            auto read=key(Op::TransferIn,int(layout.reply),1,count);
            read.layout=Layout::MappedPacket;
            p.add(back,read,lookup(read),{inbox},{ready_rows},-1,arrivals);
            returned.bind(p,back,*collect,capture,issue);
            consume.push_back(ready_rows);
        }
        const int post=p.segment(owner);
        auto red=key(Op::Reduce,k,h,count);
        std::vector<int> last;
        if(layout.direct){
            red.layout=Layout::MappedPacket;
            last=arrivals;
        }
        if(shared_final>=0)last.push_back(shared_final);
        if(main_part>=0)last.push_back(main_part);
        p.add(post,red,regis.bind(red),consume,{result},-1,last);
        finish.bind(p,post,main,capture,issue);
        main.select();
    }
public:
    ExpertExecutor(LayerSpec model,int origin,const std::vector<Device>&cards,const Source &source,
                   const Registry &registry,bool graphs=true,ReturnPolicy policy=ReturnPolicy::Individual,const RouterBinary *driver=nullptr,
                   DecoderStreams *pool=nullptr):
        m(model),owner(origin),family(source.kind),layout(place_experts(model,cards,origin,policy,source)),physical(cards),stream_pool(pool),binary(driver),capture(graphs),h(m.hidden),i(m.intermediate),
        k(m.route.k),e(m.route.experts),rank_bytes(sizeof(Rank)*k),main(owner,pool),count(int(layout.placement.banks.size())){
        for(auto &d:cards){
            require(d.cc==capability(d.id),"planned architecture differs from installed device");
            targets.emplace_back(d.id,d.cc);
        }
        if(family!=FeedKind::Routed){build_fixed(source,registry);return;}
        build(source,registry,pool);
        return_order.bind("moe",int(remote.size()),0,[&](int j){return remote[j]->bank.estimated_us;});
        return_order.permute(remote);
        if(layout.ranked){
            completion=remote;
            auto &home=*std::find_if(cards.begin(),cards.end(),[&](const auto &d){return d.id==origin;});
            arrival.bind(int(remote.size()),home.launch_us,[&](int j){
                auto &b=remote[j]->bank;
                auto &peer=*std::find_if(cards.begin(),cards.end(),[&](const auto &d){return d.id==b.device;});
                return b.estimated_us+peer.host_p90-peer.host_median;
            });
            arrival.gather(completion);
        }
    }
    ExpertExecutor(const ExpertExecutor&)=delete;ExpertExecutor&operator=(const ExpertExecutor&)=delete;
    // A grouped-GEMM planner may consume these same banks for batches. No token batching is implicit.
    const LayoutPlan &placement()const{return layout;}
    // Build batched descriptors once at integration time, outside step().
    // Only the grouped projection weights are exposed. Decode stays single-token.
    std::vector<GroupedView> grouped_views()const {
        const size_t plane=size_t(h)*i;
        std::vector<GroupedView> groups;groups.reserve(parts.size());
        for(auto &part:parts){
            const auto &b=part->bank;
            const auto *w=part->parameters.get<half>();
            require(plane*6*b.count==b.bytes && part->parameters.bytes==b.bytes,
                    "grouped view differs from bank layout");
            groups.push_back({b.device,b.begin,b.count,h,i,w,w+plane,w+2*plane,3*plane,
               layout.order.logical.empty()?nullptr:layout.order.logical.data(),layout.placement.address.data(),e});
        }
        return groups;
    }
    const Program &program()const{return p;}
    // Bind only after the last tuning refresh for this request.
    void connect_banks(){
        if(!group_banks || remote.empty())return;
        require(!signal && layout.direct && !std::getenv("P60_CHAIN_OWNER"),
            "bank graph expects direct CPU views and unextended local work");
        std::vector<ParallelGraph::Arm> parts;
        if(local_compute.id>=0)parts.push_back({&main,&local_compute});
        for(auto *part:remote)parts.push_back({part->compute.get(),&part->graph});
        if(parts.size()>1)banks.build(main,p,parts,[this](const Node &n,cudaStream_t s){emit(n,s);});
    }
    void signal_report(std::ostream &out)const{
        if(map_input)for(const auto &op:p.ops)if(op.chosen.impl==Kernel::MappedWords)
            out<<"expert_read device="<<op.device<<" bytes="<<op.key.columns<<"\n";
        if(fixed)out<<"fixed_ffn gated="<<(family==FeedKind::Gated)<<" weight_bytes="<<shared.bytes
                    <<" workspace_bytes="<<workspace.bytes-shared.bytes<<"\n";
        if(layout.rank_budget)out<<"rank_distribution choices="<<e<<" selected="<<k<<" banks="<<count
                 <<" issue_us="<<layout.submit_us<<" expected_us="<<layout.team_us<<"\n";
        if(layout.team_trials){
            out<<"bank_team physical="<<physical.size()<<" active="<<count<<" trials="<<layout.team_trials
               <<" estimate_us="<<layout.team_us<<" submit_us="<<layout.submit_us<<" devices=";
            for(auto &b:layout.placement.banks)out<<b.device<<"/"<<b.count<<",";
            out<<"\n";
        }
        for(const auto &n:p.ops)if(n.key.ordered_router())
            out<<"selector_binding threads="<<n.chosen.threads<<" cached="<<reused_selector<<"\n";
        for(const auto &n:p.ops)if(n.chosen.impl==Kernel::RankPublish || n.chosen.impl==Kernel::RankBound)
            out<<"rank_publish early="<<int(n.chosen.impl==Kernel::RankBound)<<" bytes="<<pinned.bytes<<" threads="<<n.chosen.threads<<"\n";
        for(const auto &n:p.ops)if(n.chosen.impl==Kernel::RankTile256)
            out<<"rank_tiles bound=1\n";
        if(expert_order.last && !banks.active() && local_compute.id>=0 && !remote.empty())
            out<<"branch_policy moe_last=1 remote="<<remote.size()<<"\n";
        size_t a=layout.primary.count,b=layout.primary.bytes,pad=layout.primary.padding();
        for(auto &bank:parts){
            auto &spec=bank->bank.device==owner?layout.same:layout.other;
            a+=spec.count;b+=spec.bytes;pad+=spec.padding();
        }
        out<<"expert_workspace views="<<a<<" allocations="<<(parts.size()+1)<<" bytes="<<b<<" padding="<<pad<<"\n";
        if(std::getenv("P60_SPREAD_EXPERTS"))out<<"expert_layout banks="<<count<<" placed="<<layout.order.logical.size()
               <<" initial="<<layout.order.initial<<" assigned="<<layout.order.assigned<<"\n";
        if(placement::prioritize("moe"))out<<"branch_order expert="<<return_order.changed<<" total="<<remote.size()<<"\n";
        if(!arrival.order.empty() && !banks.active())out<<"arrival_order expert="<<arrival.moved<<" total="<<completion.size()<<"\n";
        if(group_banks)banks.report(out);
        if(!signal)return;
        size_t embedded=0,received=0;
        for(auto *t:remote){
            embedded+=t->graph.event_in_graph;
            received+=t->graph.wait_in_graph;
        }
        if(graph_wait)out<<"expert_waits captured="<<received<<" total="<<remote.size()<<"\n";
        for(const auto &n:p.ops)if(n.chosen.impl==Kernel::SharedPacket)
            out<<"shared_packet count="<<n.key.columns<<" bytes="<<2*n.key.columns<<"\n";
        out<<"worker_signals captured="<<embedded<<" total="<<remote.size()<<"\n";
    }
    template<class Trace>void observe(Trace &trace,int layer,size_t t)const{
        if(!shared_act.p || !mask.p)return;
        trace.save(main,layer,t,"moe",{{"gate",shared_act.p,sizeof(float)*size_t(m.shared_width)},
                   {"shared",shared_result.p,shared_result.bytes},{"scalar",mask.p,mask.bytes},
                   {"logits",logits.p,logits.bytes},{"out",out.p,out.bytes}});
        if(layout.ranked && m.native_branches){
            static_assert(sizeof(Rank)==24);
            trace.save(main,layer,t,"ranks",{{"id",&owner,sizeof(owner),true},
                {"rank",packet.p,rank_bytes},{"cpu",cpu_rows.p,cpu_rows.bytes,true}});
            if(local)trace.save(main,layer,t,"partial",{{"local",local->response.p,local->response.bytes}});
        }
    }
    void phase_project(const Node &n,cudaStream_t st,dense::Fp32Projection *math){
        if(math && math->accepts(n.key)){
            math->project(n.key,st,ptr<float>(n.input[0]),ptr<float>(n.input[1]),ptr<float>(n.output[0]));
        }else emit(n,st);
    }
    void prompt_gates(StepPlan::Versions &versions,bool shared_enabled,bool routed_enabled,bool down,bool indexed_warp,
                      dense::Fp32Projection *math,bool joined){
        require(!banks.active() && m.native_branches && prompt.empty(),"incompatible expert variant");
        auto change=[&](const Graph &old,const Lane &lane){
            if(old.id<0)return;
            const int first=p.segments.at(old.id).first;
            std::vector<Node> nodes;
            for(int i=first;i<old.limit;++i){
                if(shared_enabled || routed_enabled || (math && p.ops[i].key.op==Op::SharedRouted &&
                    (p.ops[i].key.semantics&4u)))moe::GateGroup::expand(p.ops[i],nodes);
                else nodes.push_back(p.ops[i]);
            }
            bool different=false;
            for(auto &n:nodes){
                // The prompt may replace the joint gate with a wide
                // matrix operation. Always read its full FP32 writer.
                if(n.chosen.impl==Kernel::SharedPacket){
                    n.key.input=Scalar::F32;n.key.semantics=0;
                    n.chosen=lookup(n.key);
                    require(n.chosen.impl==Kernel::SharedTail,"prompt shared projection");
                    different=true;
                }
                if(math && math->accepts(n.key))different=true;
                if((n.key.op==Op::Shared && shared_enabled) || (n.key.op==Op::GateUp && routed_enabled)){
                    require(n.key.sum==Sum::LegacyGateF32,"unexpected gate order");
                    n.key.sum=Sum::PairedF16;
                    const bool warp=indexed_warp && n.key.op==Op::GateUp;
                    if(warp)n.key.semantics=32;
                    n.chosen=lookup(n.key);
                    require(n.chosen.impl==(warp?Kernel::PromptWarp:Kernel::PromptPairs),"unsupported paired gate");
                    different=true;
                }else if(down && n.key.op==Op::Down && n.key.sum==Sum::LegacyDownF16){
                    n.key.sum=Sum::SharedTree;
                    n.chosen=lookup(n.key);
                    require(n.chosen.impl==Kernel::RoutedTail,"unsupported prompt reduction");
                    different=true;
                }
            }
            if(!different)return;
            auto g=std::make_unique<Graph>();
            g->record(lane,[&](cudaStream_t st){
                if(old.wait_in_graph)check(cudaStreamWaitEvent(st,main.done,cudaEventWaitExternal));
                for(const auto &n:nodes)phase_project(n,st,math);
                if(old.event_in_graph)check(cudaEventRecordWithFlags(lane.done,st,cudaEventRecordExternal));
            });
            require(old.exec && g->exec && versions.emplace(old.exec,g.get()).second,"phase graph capture");
            prompt.push_back(std::move(g));
        };
        if(math && !joined)change(route,main);
        change(local_compute,main);
        for(auto *part:remote)change(part->graph,*part->compute);
        main.select();
    }
    const Lane &origin_lane()const{return main;}
    const LayerSpec &spec()const{return m;}
    bool routed()const{return family==FeedKind::Routed;}
    FeedSpec feed()const{return fixed?fixed->spec:FeedSpec::routed(m);}
    int origin_cc()const{return key(Op::Gemv,1,1).cc;}
    cudaStream_t stream()const{return main.stream;}
    float *x()const{return packet.get<float>(rank_bytes);}
    const float *y()const{return out.get<float>();}
    const Rank *selected()const{return packet.get<Rank>();}
    int encode_boundary(cudaStream_t stream,bool entry,dense::Fp32Projection *math=nullptr){
        return (entry?route:finish).append(p,main,stream,[this,math](const Node&n,cudaStream_t s){phase_project(n,s,math);});
    }
    int encode_local(cudaStream_t stream){
        if(expert_order.last || banks.active() || !local_compute.exec || local_compute.id<0)return 0;
        require(stream==main.stream,"foreign expert entry stream");
        if(!remote.empty())check(cudaEventRecordWithFlags(main.done,stream,cudaEventRecordExternal));
        return local_compute.append(p,main,stream,[this](const Node &n,cudaStream_t s){emit(n,s);});
    }
    void run_branches(bool issued=false,Submit q={}){q.select(main);dispatch(issued,q);}
    // Enqueue the next operation on stream() or wait for that stream before reusing outputs.
    void step(Submit q={}){
        auto issue=[this](const Node&n,cudaStream_t s){emit(n,s);};
        q.select(main);q.issue(route,p,main,issue);
        dispatch(false,q);q.issue(finish,p,main,issue);
    }
private:
    // The boundaries of this interval are also valid capture boundaries.
    // All worker launches, host pages and cross-device events remain here.
    void dispatch(bool owner_issued=false,Submit q={}){
        if(fixed)return;
        if(banks.active()){
            require(!owner_issued,"owner branch issued twice");
            banks.issue(main,q);return;
        }
        auto issue=[this](const Node&n,cudaStream_t s){emit(n,s);};
        q.fork(expert_order,main,int(remote.size()),local_compute.id>=0,owner_issued,
            [&](){q.issue(local_compute,p,main,issue);},
            [&](int i){return std::make_pair(remote[i]->compute.get(),&remote[i]->graph);},
            [&](int i){auto *b=remote[i];q.issue(b->graph,p,*b->compute,issue);});
        if(layout.ranked){
            if(layout.direct){
                for(auto *t:completion)q.wait(main,*t->compute);
                return;
            }
            for(auto *t:completion)q.wait(*collect,*t->compute);
            q.issue(returned,p,*collect,issue);q.publish(*collect);
            q.wait(main,*collect);return;
        }
        // Return streams are independent. A slow branch cannot stall uploads on the other branches.
        collect_pages(q,main,remote.size(),
            [&](size_t j)->const Lane&{return *remote[j]->compute;},
            [&](size_t j)->const Lane&{return *remote[j]->upload;},
            [&](size_t j,const Lane &to){q.issue(remote[j]->ingest,p,to,issue);});
    }
public:
    void synchronize(){main.select();check(cudaStreamSynchronize(main.stream));}
    ~ExpertExecutor(){
        cudaSetDevice(owner);cudaStreamSynchronize(main.stream);
        if(banks.active())banks.clear();
        if(collect)cudaStreamSynchronize(collect->stream);
        for(auto t:remote){
            cudaSetDevice(t->bank.device);cudaStreamSynchronize(t->compute->stream);
            if(t->upload){cudaSetDevice(owner);cudaStreamSynchronize(t->upload->stream);}
        }
    }
};
} // namespace p60

