#pragma once
#include "p60_runtime.cuh"
#include <cstdint>
#include "p60_branch_plan.cuh"
#include "p60_device_issuers.cuh"

namespace p60 {
// The graph handles, events and cursors belong to the bound Program(s).
// This object has a shorter lifetime. It does not own any device memory.
// No CUDA calls are made while lowering. If a segment cannot be captured,
// the caller can still issue the original kernels for the entire span.
struct StepPlan {
    struct Uncaptured {};
    // Replay reads exactly the stream, executable, release, device and
    // contiguous host-wait range. Source graphs are compile-time data.
    struct Packet {
        cudaStream_t stream;
        cudaGraphExec_t graph;
        cudaEvent_t release;
        uint32_t first;
        int16_t select;
        uint16_t host_waits;
    };
    std::vector<const Graph *> sources;
    std::vector<cudaEvent_t> lane_events;
    struct Fan {uint32_t first,middle,end;};
    std::vector<Fan> fans;
    unsigned parallel_packets=0;
    bool per_card=false;
    struct Cursor {int *host;int limit;};
    struct Count {uint64_t *value;unsigned increment;};
    std::vector<Packet> code;
    std::vector<cudaEvent_t> waits;
    std::vector<int *> cursors;
    std::vector<Count> counts;
    int current=-1;
    Cursor bound{nullptr,0};
    unsigned graphs=0,signals=0,switches=0,merged=0;
    unsigned joins=0,embedded=0,overlapped=0,consumed=0;
    size_t calls=0;
    bool ready=false;

    Packet &packet(const Lane &lane,bool fresh=false){
        // A packet is wait* -> graph? -> signal?. Never move a dependency
        // through a graph, an intervening lane, or an embedded event.
        if(fresh || code.empty() || code.back().stream!=lane.stream ||
           code.back().release || current!=lane.device){
            bool change=current!=lane.device;
            require(lane.device>=0 && lane.device<=INT16_MAX && waits.size()<=UINT32_MAX,
                    "step stream or wait offset out of range");
            code.push_back({lane.stream,nullptr,nullptr,uint32_t(waits.size()),
                            int16_t(change?lane.device:-1),0});
            sources.push_back(nullptr);
            lane_events.push_back(lane.done);
            switches+=change;current=lane.device;
        }
        return code.back();
    }
    void after(const Lane &lane,cudaEvent_t event){
        auto &p=packet(lane,!code.empty() && code.back().graph);
        if(std::find(waits.begin()+p.first,waits.end(),event)!=waits.end()){++merged;return;}
        waits.push_back(event);
    }
    void launch(const Lane &lane,const Graph &g){
        if(!g.exec)throw Uncaptured{};
        auto &p=packet(lane,!code.empty() && code.back().graph);
        sources.back()=&g;p.graph=g.exec;++graphs;
    }
    void signal(const Lane &lane){packet(lane).release=lane.done;++signals;}
    void advance(int &pos,int limit){
        require(pos>=0 && pos<limit,"context exhausted while binding decoder");
        cursors.push_back(&pos);
        if(!bound.host || limit-pos<bound.limit-*bound.host)bound={&pos,limit};
    }
    void count(uint64_t &total,unsigned n){counts.push_back({&total,n});}
    // CUDA work occurs after lowering. Keep each original packet intact
    // for prefix specialization. Only the launch handle and host range
    // change. Replaying a plan never inspects the graph or reads a policy.
    void assemble(){
        const char *arg=std::getenv("P60_JOIN_MIN");
        const unsigned threshold=arg?unsigned(std::atoi(arg)):0;
        int previous=-1;
        const bool siblings=std::getenv("P60_JOIN_ROOTS")!=nullptr;
        const bool sink=std::getenv("P60_JOIN_OWNER")!=nullptr;
        require(!sink || !siblings,"ambiguous owner join");
        joins=embedded=overlapped=consumed=0;
        for(size_t i=0;i<code.size();++i){
            auto &p=code[i];
            auto *source=sources[i];
            const size_t end=i+1<code.size()?code[i+1].first:waits.size();
            const size_t n=end-p.first;
            require(end<=UINT32_MAX && n<=UINT16_MAX,"step dependency range");
            p.graph=source?source->exec:nullptr;
            p.host_waits=uint16_t(n);
            if(threshold<2 || n<threshold)continue;
            size_t at=i;
            if(siblings || sink){
                // The worker recordings have already been submitted.
                // Move only through the immediately preceding local graph,
                // never past a release, another wait, or a stream switch.
                if(!i || p.select>=0 || p.stream!=code[i-1].stream ||
                   p.first!=code[i-1].first || code[i-1].release)continue;
                if(siblings)at=i-1;
            }
            const auto *body=sources[at];
            if(!body || !body->recipes)continue;
            if(previous<0)check(cudaGetDevice(&previous));
            if(siblings && !body->recipes->independent())continue;
            cudaGraph_t lead=nullptr;
            if(sink){
                const auto *before=sources[i-1];
                if(!before || !before->recipes || !before->recipes->kernel_chain() ||
                   before->d!=source->d || before->exec!=code[i-1].graph)continue;
                lead=before->recipes->captured;
            }
            code[at].graph=body->recipes->add({waits.begin()+p.first,waits.begin()+end},siblings,lead);
            if(lead){
                // Keep the preceding device selection at its original
                // position. Its kernels execute in the following launch.
                code[i-1].graph=nullptr;
                ++consumed;
            }
            if(siblings)overlapped+=unsigned(n);
            p.host_waits=0;
            ++joins;embedded+=unsigned(n);
        }
        if(previous>=0)check(cudaSetDevice(previous));
        lower_forks();
    }
    // Every candidate waits on exactly the same, previously published
    // producer. The graph can publish only its own lane's event. Keep all
    // embedded waits and multi-input joins on the original submission path.
    // Distinct cards own distinct streams and receiver pages. The first
    // half is submitted by the assistant; the main thread issues the last
    // half so that its current device is unchanged at the join.
    void lower_forks(){
        fans.clear();parallel_packets=0;
        per_card=std::getenv("P60_DEVICE_ISSUE")!=nullptr;
        const char *arg=std::getenv("P60_PARALLEL_ISSUE");
        if(!arg || std::getenv("P60_DEVICE_GRAPH"))return;
        const int minimum=std::atoi(arg);
        require(minimum>=2 && code.size()<=UINT32_MAX,"parallel issue range");
        auto eligible=[&](size_t i){
            const auto &p=code[i];
            const auto *g=sources[i];
            return p.host_waits==1 && p.select>=0 && p.stream && g && p.graph==g->exec &&
                   g->d==p.select && !g->wait_in_graph && waits[p.first]!=lane_events[i] &&
                   (!p.release || p.release==lane_events[i]);
        };
        for(size_t i=0;i<code.size();){
            if(!eligible(i)){++i;continue;}
            size_t j=i+1;
            for(;j<code.size() && eligible(j) && waits[code[j].first]==waits[code[i].first];++j){
                bool repeated=false;
                for(size_t t=i;t<j;++t)
                    if(code[t].select==code[j].select || lane_events[t]==lane_events[j])repeated=true;
                if(repeated)break;
            }
            if(j-i>=size_t(minimum)){
                fans.push_back({uint32_t(i),uint32_t(i+(j-i)/2),uint32_t(j)});
                parallel_packets+=unsigned(j-i);
            }
            i=j;
        }
    }
    template<class Lower>bool compile(Lower lower){
        require(!ready && code.empty(),"step plan already bound");
        if(std::getenv("P60_DYNAMIC_SUBMIT"))return false;
        try {lower(*this);}
        catch(const Uncaptured&){*this=StepPlan{};return false;}
        assemble();
        return ready=graphs!=0;
    }
    // Version only changed graph handles for a different execution phase.
    // A replacement preserves lane, buffer addresses and event ownership.
    // The owning Graph objects must stay alive for the compiled step.
    using Versions=std::map<cudaGraphExec_t,const Graph*>;
    StepPlan specialize(const Versions &versions) const {
        require(ready && !versions.empty(),"phase requires a compiled plan");
        StepPlan other=*this;
        other.calls=0;
        size_t changed=0;
        for(auto &src:other.sources)if(src){
            auto entry=versions.find(src->exec);
            if(entry!=versions.end()){
                require(entry->second && entry->second->exec && entry->second->d==src->d,"uncaptured phase variant");
                src=entry->second;++changed;
            }
        }
        require(changed==versions.size(),"phase segment is not distinct in the schedule");
        other.assemble();
        return other;
    }
    void issue(size_t first,size_t end)const{
        for(size_t i=first;i<end;++i){
            const auto &p=code[i];
            if(p.select>=0)check(cudaSetDevice(p.select));
            for(unsigned j=p.first;j<p.first+p.host_waits;++j)check(cudaStreamWaitEvent(p.stream,waits[j],0));
            if(p.graph)check(cudaGraphLaunch(p.graph,p.stream));
            if(p.release)check(cudaEventRecord(p.release,p.stream));
        }
    }
    void run(){
        require(ready && (!bound.host || *bound.host<bound.limit),"invalid decoder span or context exhausted");
        size_t at=0;
        if(!fans.empty()){
            for(const auto &f:fans){
                issue(at,f.first);
                if(per_card){
                    auto &team=backend::DeviceIssuers::current();
                    // Every packet has one published input dependency.
                    // The last branch stays here to preserve device state
                    // for any following packet with an elided select.
                    try{
                        for(size_t i=f.first;i+1<f.end;++i){
                            const auto &p=code[i];
                            team.issue(p.select,p.stream,p.graph,waits[p.first],p.release);
                        }
                        issue(f.end-1,f.end);
                    }catch(...){team.drain();throw;}
                    check(team.drain());
                }else{
                    static thread_local backend::IssueAssist worker;
                    worker.split([&]{issue(f.first,f.middle);},[&]{issue(f.middle,f.end);});
                }
                at=f.end;
            }
        }
        issue(at,code.size());
        for(int *x:cursors)++*x;
        for(auto &x:counts)*x.value+=x.increment;
        ++calls;
    }
    void dump(std::ostream &out,const char *stage)const{
        out<<"step_plan "<<stage<<" compiled="<<ready<<" packets="<<code.size()
           <<" graphs="<<(graphs-consumed)<<" waits="<<waits.size()-embedded<<" signals="<<signals
           <<" switches="<<switches<<" duplicate_waits="<<merged<<" cursors="<<cursors.size()
           <<" replays="<<calls<<"\n";
        if(ready)out<<"replay_layout "<<stage<<" packet="<<sizeof(Packet)
                   <<" command_bytes="<<code.size()*sizeof(Packet)
                   <<" wait_bytes="<<(waits.size()-embedded)*sizeof(cudaEvent_t)<<"\n";
        if(per_card && !fans.empty())out<<"device_issuers "<<stage<<" off_thread_packets="<<parallel_packets-fans.size()
                     <<" main="<<fans.size()<<" replays="<<calls<<"\n";
        if(!fans.empty())out<<"parallel_issue "<<stage<<" forks="<<fans.size()
                     <<" packets="<<parallel_packets<<" replays="<<calls<<"\n";
        if(consumed)out<<"consumer_joins "<<stage<<" folded="<<consumed<<" events="<<embedded<<"\n";
        if(overlapped)out<<"sibling_arrivals "<<stage<<" events="<<overlapped<<"\n";
        if(joins)out<<"compiled_joins "<<stage<<" packets="<<joins<<" events="<<embedded<<"\n";
    }
};

// Bind the observable output schedule and, where supported, the
// state-only prefix. Distinct prompt arithmetic is overlaid only on
// surviving graphs. The last prompt position must produce logits.
struct PhasePlan {
    StepPlan decode,history,prompt,leading;
    template<class Schedule,class Prepare,class Emit>
    void bind(const Schedule &all,const Schedule &writes,bool replay,Prepare prepare,Emit emit){
        if(!decode.compile([&](StepPlan &s){emit(s,all);} ))return;
        if(replay && writes.removed){
            prepare();
            history.compile([&](StepPlan &s){emit(s,writes);});
        }
    }
    void specialize(const StepPlan::Versions &variants,bool preserve_prefix=false){
        if(preserve_prefix)leading=history.ready?history:decode;
        prompt=decode.specialize(variants);
        if(!history.ready)return;
        StepPlan::Versions retained;
        for(const auto *src:history.sources)if(src){
            const auto it=variants.find(src->exec);
            if(it!=variants.end())retained.insert(*it);
        }
        if(!retained.empty())history=history.specialize(retained);
    }
    StepPlan &select(bool output,bool input,bool first_panels=false){
        if(first_panels && leading.ready)return leading;
        if(!output && history.ready)return history;
        if(input && prompt.ready)return prompt;
        return decode;
    }
    void dump(std::ostream &out)const{
        decode.dump(out,"blocks");
        if(leading.ready)leading.dump(out,"leading");
        if(prompt.ready)prompt.dump(out,"prompt");
        if(history.ready)history.dump(out,"history");
    }
};

// One emitter for live calibration/profiling and for the static compiler.
// Callables never escape the lowering pass. The decode hot path is run().
struct Submit {
    StepPlan *out=nullptr;
    void select(const Lane &lane)const{if(!out)lane.select();}
    void wait(const Lane &lane,cudaEvent_t event)const{
        if(out)out->after(lane,event);else check(cudaStreamWaitEvent(lane.stream,event,0));
    }
    void wait(const Lane &lane,const Lane &source)const{wait(lane,source.done);}
    void publish(const Lane &lane)const{if(out)out->signal(lane);else lane.publish();}
    void launch(const Lane &lane,const Graph &g)const{
        if(out)out->launch(lane,g);else check(cudaGraphLaunch(g.exec,lane.stream));
    }
    template<class Fn>void issue(const Graph &g,const Program &p,const Lane &lane,Fn fn)const{
        if(out){
            require(g.d==lane.device,"bound graph belongs to another device");
            out->launch(lane,g);
        }else g.issue(p,lane,fn);
    }
    template<class Local,class Arm,class Run>
    void fork(const placement::ForkOrder &order,const Lane &owner,int count,
              bool local,bool issued,Local issue_owner,Arm arm,Run run)const{
        if(!issued && count)publish(owner);
        bool home=true;
        auto back=[&](){if(!home){select(owner);home=true;}};
        order.lower(count,local,issued,[&](){back();issue_owner();},[&](int i){
            const auto part=arm(i);
            const auto &lane=*part.first;
            const auto &graph=*part.second;
            select(lane);home=false;
            if(!graph.wait_in_graph)wait(lane,owner);
            run(i);
            if(!graph.event_in_graph)publish(lane);
        });
        back();
    }
    void advance(int &pos,int limit)const{if(out)out->advance(pos,limit);else ++pos;}
    void count(uint64_t &total,unsigned n=1)const{if(out)out->count(total,n);else total+=n;}
};
// Owners can overlap DMA from several independently produced pinned
// pages. The source event follows D2H. Only depend on this page for its
// H2D, and join all uploads before reading or reusing the staging region.
// Sources and destination lanes are fixed by placement at request binding.
template<class Source,class Target,class Upload>
inline void collect_pages(Submit q,const Lane &owner,size_t count,Source source,Target target,Upload upload){
    for(size_t i=0;i<count;++i){
        const Lane &to=target(i);
        require(to.device==owner.device && to.stream!=owner.stream,"incorrect upload lane");
        q.wait(to,source(i));
        upload(i,to);
        q.publish(to);
    }
    for(size_t i=0;i<count;++i)q.wait(owner,target(i));
}
} // namespace p60
