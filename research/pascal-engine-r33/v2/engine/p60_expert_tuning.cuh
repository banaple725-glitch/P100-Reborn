#pragma once
#include "p60_calibrate.cuh"
#include "p60_executor.cuh"
#include <iostream>
#include <set>
namespace p60 {
// Calibration is opt-in. Called only after the normal layer has returned
// actual ranks, scratch and outputs. No synthetic rank, row or token is
// introduced. Only slots assigned to this device can be read or compared.
struct ExpertCalibration {
    static bool eligible(const Key &k,Kernel impl){
        if(impl==Kernel::BankGate || impl==Kernel::BankDown)
            return k.binding_device>=0 && k.cc==60 && k.k==8;
        return k.sum==Sum::WarpF32 && (impl==Kernel::PackedGate || impl==Kernel::PackedDown);
    }
    // Keep calibration off the live rank/packet storage. The current
    // request's precompiled router can be part of a larger captured mixer.
    // Install the winning choice on the next bind, before any capture.
    static size_t selector(ExpertExecutor &op,Registry &db,const std::vector<Rank> &expected){
        for(const auto &node:op.p.ops){
            const auto &key=node.key;
            if(!key.ordered_router() || db.measured(key))continue;
            const auto choices=Registry::variants(key,{Kernel::Route256,Kernel::RankTile256,Kernel::RankPair256},{32,128});
            const auto &lane=op.origin_lane();
            KernelTrials timer(db,key,lane);
            Storage out;out.reserve(lane.device,op.rank_bytes);
            std::vector<Rank> got(expected.size());
            require(got.size()*sizeof(Rank)==op.rank_bytes,"selector output extent");
            auto run=[&](Choice c){
                moe::Router::launch(c,op.m.route,op.logits.get<float>(),nullptr,
                                        op.map.get<Slot>(),out.get<Rank>(),lane.stream);
            };
            for(auto c:choices){
                run(c);
                check(cudaStreamSynchronize(lane.stream));
                check(cudaMemcpy(got.data(),out.p,out.bytes,cudaMemcpyDeviceToHost));
                require(!std::memcmp(got.data(),expected.data(),out.bytes),"router candidate changed rank packet");
                const double us=timer.measure(c,32,run);
                std::cout<<"selector_candidate device="<<lane.device<<" impl="<<int(c.impl)<<" threads="<<c.threads
                         <<" us="<<us<<" exact=1\n";
            }
            return choices.size();
        }
        return 0;
    }
    static size_t update(ExpertExecutor &op,Registry &db,const std::vector<Rank> &ranks,bool defer=false){
        auto &p=op.p;
        size_t solved=selector(op,db,ranks)?1:0;
        for(auto &n:p.ops){
            const Key &key=n.key;
            const auto stock=lookup(key);
            if(!eligible(key,stock.impl))continue;
            bool gate=stock.impl==Kernel::PackedGate || stock.impl==Kernel::BankGate;
            bool native=stock.impl==Kernel::BankGate || stock.impl==Kernel::BankDown;
            if(db.measured(key))continue;
            bool shared=n.bank<0;
            std::vector<size_t> slots;
            if(shared)slots.push_back(0);
            else for(size_t j=0;j<ranks.size();j++)if(ranks[j].slot.device==n.device)slots.push_back(j);
            if(slots.empty())continue;
            Lane lane(n.device);
            const auto &dst=p.buffers.at(n.output.at(0));
            const size_t stride=size_t(key.rows)*(native && gate?sizeof(half):sizeof(float));
            require((slots.back()+1)*stride<=dst.bytes,"rank output extent");
            auto read=[&](){
                check(cudaStreamSynchronize(lane.stream));
                std::vector<unsigned char> snapshot(stride*slots.size());
                for(size_t j=0;j<slots.size();j++){
                    auto *target=snapshot.data()+j*stride;
                    if(dst.pinned_view<0){
                        check(cudaMemcpy(target,static_cast<const char*>(dst.address)+slots[j]*stride,stride,cudaMemcpyDeviceToHost));
                    }else{
                        const auto &page=p.buffers.at(dst.pinned_view);
                        std::memcpy(target,static_cast<const char*>(page.address)+slots[j]*stride,stride);
                    }
                }
                return snapshot;
            };
            auto expected=read();
            KernelTrials timer(db,key,lane);
            Node trial=n;
            auto candidates=native?
                Registry::variants(key,{stock.impl,gate?Kernel::ActiveGate:Kernel::ActiveDown,
                                               gate?Kernel::ActivePairGate:Kernel::ActivePairDown,
                                               Kernel::ExpertCacheL2,Kernel::ExpertStream,Kernel::ReplyPair}):
                (!shared && key.k>=2 && key.k<=32)?
                Registry::variants(key,{stock.impl,gate?Kernel::PackedGatePtx:Kernel::PackedDownPtx,
                            gate?Kernel::LocalGate:Kernel::LocalDown,gate?Kernel::DualGate:Kernel::DualDown}):
                Registry::variants(key,{stock.impl,gate?Kernel::PackedGatePtx:Kernel::PackedDownPtx});
            for(auto choice:candidates){
                    const auto impl=choice.impl;const int threads=choice.threads;
                    if(native && impl==stock.impl && threads!=stock.threads)continue;
                    trial.chosen=choice;
                    op.emit(trial,lane.stream);
                    require(expected==read(),"expert candidate changed active output bytes");
                    double us=timer.measure(choice,32,[&](Choice){op.emit(trial,lane.stream);});
                    std::cout<<"expert_candidate op="<<int(key.op)<<" device="<<n.device<<" local="<<slots.size()
                             <<" shared="<<shared<<" impl="<<int(impl)<<" threads="<<threads
                             <<" us="<<us<<" exact=1\n";
            }
            auto selected=db.bind(key);
            ++solved;
            std::cout<<"expert_binding op="<<int(key.op)<<" device="<<n.device<<" shared="<<shared
                     <<" impl="<<int(selected.impl)<<" threads="<<selected.threads<<"\n";
        }
        if(!defer)apply(op,db);
        op.main.select();
        return solved;
    }
    // At a request boundary, the most recent active ranks and their output
    // rows are still resident. Preserve all mappings for the next capture.
    static size_t current(ExpertExecutor &op,Registry &db,bool defer){
        std::vector<Rank> ranks(op.spec().route.k);
        op.origin_lane().select();
        check(cudaMemcpy(ranks.data(),op.selected(),ranks.size()*sizeof(Rank),cudaMemcpyDeviceToHost));
        return update(op,db,ranks,defer);
    }
    struct Summary {
        size_t bindings=0,reused=0,learned=0,stream=0,cache=0,active=0,paired=0;
        std::set<std::string> unique;
        void inspect(ExpertExecutor &op,const Registry &db){
            for(auto &node:op.p.ops){
                if(!eligible(node.key,lookup(node.key).impl))continue;
                ++bindings;unique.insert(node.key.identity());
                reused+=db.measured(node.key);
                auto k=node.chosen.impl;
                stream+=k==Kernel::ExpertStream;
                cache+=k==Kernel::ExpertCacheL2;
                paired+=k==Kernel::ReplyPair;
                active+=k==Kernel::ActiveGate || k==Kernel::ActivePairGate ||
                        k==Kernel::ActiveDown || k==Kernel::ActivePairDown;
            }
        }
        void dump(std::ostream &os)const{
            os<<"expert_registry bindings="<<bindings<<" unique="<<unique.size()<<" reused="<<reused
              <<" learned="<<learned<<" stream="<<stream<<" l2="<<cache<<" active="<<active<<" reply_pair="<<paired<<"\n";
        }
    };
    // One earlier layer can be missing an active rank for a worker whose
    // exact binding is learned by a later layer. Apply only after the scan.
    static size_t apply(ExpertExecutor &op,const Registry &db){
        auto &p=op.p;
        std::set<int> changed;
        for(auto &n:p.ops){
            const auto impl=lookup(n.key).impl;
            if(!eligible(n.key,impl) || !db.measured(n.key))continue;
            const auto choice=db.bind(n.key);
            if(choice.impl==n.chosen.impl && choice.threads==n.chosen.threads)continue;
            n.chosen=choice;
            changed.insert(n.segment);
        }
        // The owner was synchronized by the caller, including every return
        // edge. Re-capture only changed segments. Keep all mapped storage.
        auto refresh=[&](Graph &g,const Lane &l,bool signal=false){
            if(!changed.count(g.id))return;
            l.select();
            if(g.exec){check(cudaGraphExecDestroy(g.exec));g.exec=nullptr;}
            p.segments.at(g.id).captured=false;
            g.bind(p,g.id,l,op.capture,[&](const Node &n,cudaStream_t s){op.emit(n,s);},1,signal,signal && op.graph_wait?op.main.done:nullptr);
        };
        refresh(op.local_compute,op.main);
        for(auto t:op.remote)refresh(t->graph,*t->compute,op.signal);
        op.main.select();
        return changed.size();
    }
};
} // namespace p60
