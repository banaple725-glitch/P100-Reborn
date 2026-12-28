#pragma once
#include "p60_parallel_graph.cuh"
#include "p60_stage_time.cuh"
#include "p60_block_flow.hpp"
namespace p60 {
// All static operator bindings live in the shared V2 Program. A group has
// one CUDA stream and an optional graph. Host transfers remain visible.
using Dispatch=std::function<void(cudaStream_t)>;
struct GraphProgram {
    Program plan;
    bool prime=false;
    std::vector<Dispatch> calls;
    struct Group {
        Lane lane;
        Graph graph;
        int segment;
        std::vector<Group*> waits;
        bool publish=false;
        int span=1;
        explicit Group(int d,DecoderStreams &streams,int s):lane(d,&streams),segment(s){}
    };
    DecoderStreams streams;
    std::vector<std::unique_ptr<Group>> parts;
    // Logical storage descriptors survive capture. Multiple time-separated
    // views can start at the same address and still have different shapes.
    std::map<const Storage*,int> address;
    int bind(Storage &a,const std::string &name,Dynamic dyn=Dynamic::None){
        auto it=address.find(&a);
        if(it!=address.end())return it->second;
        int id=plan.buffer(a.d,a.bytes,a.p,dyn,name,true);
        address[&a]=id;return id;
    }
    // A calibrated kernel may need the actual operand values at the
    // first missing shape. Deferred binding has already recorded all its
    // producers. Submit the prefix once, including the pending waits of
    // the current (possibly empty) group. Subsequent ops continue live.
    void materialize_inputs(){
        if(prime)return;
        require(!parts.empty(),"missing producer group");
        for(auto &part:parts){
            auto &g=*part;
            g.lane.select();
            for(auto *from:g.waits)g.lane.wait(from->lane);
            const auto &range=plan.segments.at(g.segment);
            for(int i=range.first;i<range.end;++i)
                calls.at(plan.ops[i].bank)(g.lane.stream);
            check(cudaPeekAtLastError());
            if(part.get()!=parts.back().get())g.lane.publish();
        }
        prime=true;
    }
    Group* start(int d,const std::vector<Group*> &previous={}){
        if(prime && !parts.empty()){
            auto &last=*parts.back();last.lane.select();last.lane.publish();
        }
        auto &p=parts.emplace_back(std::make_unique<Group>(d,streams,plan.segment(d)));
        for(auto *g:previous)if(g && g->lane.device!=d){
            g->publish=true;p->waits.push_back(g);
            if(prime)p->lane.wait(g->lane);
        }
        return p.get();
    }
    void op(Key key,Choice c,std::vector<int> in,std::vector<int> out,Dispatch run){
        auto &g=*parts.back();
        std::vector<int> deps;
        if(plan.segments[g.segment].first==int(plan.ops.size()))
            for(auto *p:g.waits)deps.push_back(plan.segments[p->segment].end-1);
        plan.add(g.segment,key,c,std::move(in),std::move(out),int(calls.size()),std::move(deps));
        calls.push_back(std::move(run));
        if(prime){calls.back()(g.lane.stream);check(cudaPeekAtLastError());}
    }
    const EventPolicy events;
    int combined=0,captured_edges=0,declared_edges=0,event_edges=0;
    void lower(){
        std::map<cudaStream_t,int> lanes;
        std::vector<int> indexes;
        for(auto &p:parts){
            indexes.push_back(lanes.emplace(p->lane.stream,int(lanes.size())).first->second);
            declared_edges+=p->waits.size();
            p->waits.clear();p->publish=false;
        }
        auto waits=plan.dependencies(indexes);
        for(int j=0;j<int(parts.size());++j)for(int from:waits[j]){
            auto &src=*parts[from];src.publish=true;
            parts[j]->waits.push_back(&src);
            ++event_edges;
        }
    }
    ParallelGraph trunk,head;
    size_t embedded=0;
    // Prefix and vocabulary share the owner stream, so a head launch
    // observes every producer of the prefix, even on another device.
    void bind_slice(ParallelGraph &dst,size_t start,size_t stop){
        std::vector<ParallelGraph::Slice> pending;
        std::map<cudaStream_t,int> last;
        for(size_t j=start;j<stop;++j){
            const auto &item=*parts[j];
            require(item.segment==int(j),"noncanonical segment order");
            std::vector<int> pred;
            auto prev=last.find(item.lane.stream);
            if(prev!=last.end())pred.push_back(prev->second);
            for(auto *src:item.waits)if(src->segment>=int(start)){
                pred.push_back(src->segment-int(start));
                ++embedded;
            }
            last[item.lane.stream]=int(j-start);
            pending.push_back({&item.lane,item.segment,std::move(pred)});
        }
        dst.compose(parts.front()->lane,plan,pending,[&](const Node &n,cudaStream_t s){calls.at(n.bank)(s);});
        for(size_t j=start;j<stop;++j){
            auto &part=plan.segments[j];
            part.captured=true;part.joined_to=j==start?-1:int(start);
        }
        combined+=int(stop-start)-1;
    }
    // The terminal mixer owns one or more independent, durable state
    // segments. Earlier blocks, including the broadcast into this mixer,
    // retain their regular graphs. Slice the K/V writers by their actual
    // input edges. An unused attention result must not cause a D2H, route
    // or FFN launch. Join the writers before advancing the shared cursor.
    struct Terminal {
        size_t first=0,stop=0;
        int advance=-1;
        bool enabled=false;
        int kept=0,removed=0;
        std::vector<std::unique_ptr<Graph>> updates;
        Graph next;
    } state;
    void prepare_writes(){
        require(state.first<state.stop && state.stop<parts.size() && state.advance>=0,
                "terminal state extent");
        for(size_t j=state.first;j<state.stop;++j){
            auto &g=*parts[j];
            auto slice=plan.writes(g.segment);
            state.kept+=int(slice.kept.size());
            state.removed+=slice.removed;
            auto &update=state.updates.emplace_back(std::make_unique<Graph>());
            update->record(g.lane,[&](cudaStream_t st){
                slice.each(plan,[&](const Node &n){calls.at(n.bank)(st);});
            });
        }
        const auto &op=plan.ops.at(state.advance);
        const auto &owner=parts.front()->lane;
        require(op.device==owner.device && op.key.op==Op::History && op.output.size()==1 &&
                plan.buffers.at(op.output.front()).dynamic==Dynamic::CachePosition,
                "terminal cursor must be a distinct position update");
        state.next.record(owner,[&](cudaStream_t st){calls.at(op.bank)(st);});
    }
    void write_history(Submit q){
        issue(0,state.first,q);
        const auto &owner=parts.front()->lane;
        for(size_t j=state.first;j<state.stop;++j){
            const auto &g=*parts[j];
            for(auto *from:g.waits)q.wait(g.lane,from->lane);
            q.launch(g.lane,*state.updates.at(j-state.first));
            if(g.lane.stream!=owner.stream || g.publish)q.publish(g.lane);
        }
        for(size_t j=state.first;j<state.stop;++j){
            const auto &src=parts[j]->lane;
            if(src.stream!=owner.stream)q.wait(owner,src);
        }
        q.launch(owner,state.next);
    }
    void capture(bool enable,bool chain,size_t cut,const BlockFlow::Schedule &all,
                 const BlockFlow::Schedule &input){
        lower();
        if(std::getenv("P60_DEVICE_GRAPH")){
            require(enable && cut && cut<parts.size() && parts.front()->lane.stream==parts.back()->lane.stream,
                    "device graph requires common owner");
            bind_slice(trunk,0,cut);
            bind_slice(head,cut,parts.size());
            phases.decode.compile([&](StepPlan &s){trunk.issue(parts.front()->lane,Submit{&s});});
            output.compile([&](StepPlan &s){head.issue(parts.front()->lane,Submit{&s});});
            return;
        }
        for(size_t i=0;i<parts.size();){
            auto &g=*parts[i];
            int span=1;
            if(enable && chain){
                // A graph may cross multiple publication points but not a
                // wait on another device or the conditional vocabulary cut.
                for(size_t j=i+1;j<parts.size() && j!=cut && (!state.enabled || j!=state.first);++j){
                    auto &next=*parts[j];
                    if(next.lane.stream!=g.lane.stream || next.lane.device!=g.lane.device ||
                       !next.waits.empty())break;
                    ++span;
                }
            }
            int signals=0;
            g.graph.bind(plan,g.segment,g.lane,enable,[&](const Node &n,cudaStream_t st){
                calls.at(n.bank)(st);
                const auto &src=*parts[n.segment];
                const int end=plan.segments[n.segment].end;
                if((chain || events.signal) && src.publish && &n==&plan.ops[end-1]){
                    check(cudaEventRecordWithFlags(src.lane.done,st,cudaEventRecordExternal));
                    ++signals;
                }
            },span,false,g.waits.size()==1?events.ready(g.waits.front()->lane):nullptr);
            if(g.graph.exec){
                g.graph.event_in_graph=signals!=0;
                captured_edges+=signals;
                combined+=span-1;
                g.span=span;
            }else if(span>1){
                g.graph.limit=plan.segments[g.segment].end;
            }
            i+=g.span;
        }
        check(cudaGetLastError());
        if(enable){
            phases.bind(all,input,state.enabled,[&]{prepare_writes();},
                 [&](StepPlan &s,const BlockFlow::Schedule &b){
                     if(b.blocks.back().feed)issue(0,cut,Submit{&s});
                     else write_history(Submit{&s});
                 });
            output.compile([&](StepPlan &s){issue(cut,parts.size(),Submit{&s});});
        }
    }
    StageTrace trace;
    bool profile=false;
    // Sample a real decode step using the already-bound operations and the
    // same graph cuts. Keep these eager event timings out of decode records.
    void sample(int step){
        trace.start(step);
        for(auto &entry:parts){
            auto &p=*entry;p.lane.select();
            for(auto *src:p.waits)p.lane.wait(src->lane);
            auto &part=plan.segments[p.segment];
            for(int j=part.first;j<part.end;j++){
                auto &node=plan.ops[j];
                const auto &k=node.key;
                const char *name="other";int width=k.columns;
                switch(k.op){
                    case Op::Attention:name=(k.semantics&1)?"window":"full";width=k.rows;break;
                    case Op::TransferOut:name="to_cpu";break;
                    case Op::TransferIn:name="from_cpu";break;
                    case Op::Gemv:name=k.semantics?"qkv":"attention_out";break;
                    case Op::Residual:name="residual";break;
                    case Op::Norm:name="norm";break;
                    case Op::Logits:name="router";break;
                    case Op::Route:name="topk";break;
                    case Op::GateUp:name="gate";width=k.rows;break;
                    case Op::Down:name="down";break;
                    case Op::Reduce:name="combine";break;
                    case Op::Head:name="head";width=k.rows;break;
                    case Op::TopOne:name="vote";break;
                    case Op::KvAppend:name="kv";break;
                    default:break;
                }
                auto record=trace.open(p.lane,name,width);
                calls[node.bank](p.lane.stream);
                record.close();
            }
            if(p.publish)p.lane.publish();
        }
    }
    PhasePlan phases;
    StepPlan output;
    void issue(size_t start,size_t stop,Submit q){
        int current=-1;
        for(size_t j=start;j<stop;j+=parts[j]->span){
            auto &p=*parts[j];
            if(current!=p.lane.device){q.select(p.lane);current=p.lane.device;}
            if(!p.graph.wait_in_graph)for(auto *from:p.waits)q.wait(p.lane,from->lane);
            q.issue(p.graph,plan,p.lane,[this](const Node &n,cudaStream_t st){calls[n.bank](st);});
            if(p.publish && !p.graph.event_in_graph)q.publish(p.lane);
        }
    }
    void prefix(size_t cut,bool vote=true){
        auto &chosen=phases.select(vote,!vote);
        if(chosen.ready)chosen.run();else if(trunk.active())trunk.issue(parts.front()->lane);else issue(0,cut,{});
    }
    void vote(size_t cut){
        if(output.ready)output.run();else if(head.active())head.issue(parts.front()->lane);else issue(cut,parts.size(),{});
    }
    void dump(std::ostream &out)const{
        phases.dump(out);output.dump(out,"vocabulary");
        if(phases.history.ready)out<<"terminal_writes segments="<<state.updates.size()
            <<" kept="<<state.kept<<" pruned_in_mixer="<<state.removed<<"\n";
        out<<"edges declared="<<declared_edges<<" lowered="<<event_edges
           <<" captured="<<captured_edges<<" fused_segments="<<combined<<"\n";
        if(trunk.active()){
            trunk.report(out,"prefix_graph");
            head.report(out,"head_graph");
            out<<"device_graph edges="<<embedded<<"\n";
        }
        plan.dump(out);
    }
};
} // namespace p60
