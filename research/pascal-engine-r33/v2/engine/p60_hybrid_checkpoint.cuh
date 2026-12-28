#pragma once
#include "p60_checkpoint_types.hpp"
#include "p60_ple.cuh"

namespace p60 { namespace hc {
// The caller owns a single decoder and calls this API only at a complete
// token boundary. No command from this object ever launches a decode.
class HybridCheckpoint {
    struct Region {const Lane *lane;void *address;size_t size,offset;};
    std::vector<Region> parts;
    std::vector<sparse::Layer*> attention;
    TokenPath &path;
    const Lane &main;
    size_t kv=0,gdn=0,bytes=0;
    int cap=0,horizon=0;
    int ids[2]{};
    ValidationRange pending{};
    std::unique_ptr<Storage> image;
    void add(const Lane &lane,void *ptr,size_t n){
        require(ptr && n && n<=SIZE_MAX-bytes,"invalid hybrid checkpoint region");
        parts.push_back({&lane,ptr,n,bytes});
        bytes+=n;
    }
    void transfer(bool restore){
        // Expert joins and PLE replies have converged at this point. Hold
        // the caller's owner stream still before accessing other lanes.
        main.select();
        check(cudaStreamSynchronize(main.stream));
        for(const auto &r:parts){
            r.lane->select();
            void *saved=image->get<char>(r.offset);
            check(cudaMemcpyAsync(restore?r.address:saved,restore?saved:r.address,r.size,
                  restore?cudaMemcpyHostToDevice:cudaMemcpyDeviceToHost,r.lane->stream));
            check(cudaStreamSynchronize(r.lane->stream));
        }
        main.select();
    }
public:
    HybridCheckpoint(const std::vector<std::unique_ptr<HybridBlock>> &blocks,TokenPath &input)
            :path(input),main(input.lane){
        require(!blocks.empty(),"empty hybrid checkpoint");
        for(const auto &b:blocks){
            require(b && b->expert && b->ffn && b->lane().device==main.device &&
                    b->lane().stream==main.stream,"unbound checkpoint owner");
            if(b->core || b->four){
                gdn+=Recurrent::StateBytes;
                if(b->four){
                    static_assert(4*offsetof(FourWay::Data,y)==Recurrent::StateBytes);
                    for(auto &g:b->four->g)add(g->lane,g->mem,offsetof(FourWay::Data,y));
                }else add(b->lane(),b->core->mem,Recurrent::StateBytes);
            }else{
                require(bool(b->attention),"missing hybrid mixer");
                auto &q=*b->attention;
                const int end=q.shape.horizon?q.shape.horizon:q.shape.capacity;
                if(!cap){cap=q.shape.capacity;horizon=end;}
                require(q.shape.capacity==cap && end==horizon,"incompatible sparse ranges");
                attention.push_back(&q);
                kv+=q.history.backing.bytes;
                add(q.lane,q.address.p,q.address.bytes);
                add(q.lane,q.page.p,q.page.bytes);
                // Incomplete groups send their unused pooled value to row
                // zero. This is the one pooled row before the append point
                // that can change. It is contiguous in either layout.
                const size_t dummy=q.layout.cap?size_t(cap+4*(cap/16))*256:256;
                require(dummy+256<=q.pool.bytes,"invalid pooled checkpoint row");
                add(q.lane,q.pool.get<char>(dummy),256);
            }
        }
        require(!attention.empty() && horizon>0 && horizon<=cap,"missing hybrid KV domain");
        add(main,path.window.p,path.window.bytes);
        add(main,blocks.back()->result(),8192*sizeof(float));
    }
    HybridCheckpoint(const HybridCheckpoint&)=delete;
    HybridCheckpoint& operator=(const HybridCheckpoint&)=delete;
    StateUsage usage()const{
        StateUsage u;
        u.positions=attention.front()->position;
        for(auto *q:attention)require(q->position==u.positions,"incomplete hybrid step");
        u.capacity=cap;
        u.kv_reserved=kv;
        u.kv_live=0;
        for(auto *q:attention)u.kv_live+=q->history.layout.live_bytes(u.positions);
        u.recurrent=gdn+path.window.bytes;
        u.checkpoint=bytes+sizeof(ids);
        return u;
    }
    ValidationRange range(int n)const{
        auto u=usage();
        require(n>0 && n<=horizon-u.positions,"batch exceeds planned hybrid span");
        return {u.positions,u.positions+n,cap};
    }
    ValidationRange save(int n){
        require(!image,"hybrid checkpoint already open");
        pending=range(n);
        image=std::make_unique<Storage>();
        try{
            image->reserve(-1,bytes);
            std::copy_n(path.recent,2,ids);
            transfer(false);
        }catch(...){image.reset();throw;}
        return pending;
    }
    void commit(){
        require(bool(image),"missing hybrid checkpoint");
        const int n=usage().positions;
        require(n>=pending.first && n<=pending.limit,"hybrid commit outside saved range");
        image.reset();
    }
    void restore(){
        require(bool(image),"missing hybrid checkpoint");
        // All other KV rows occupy an append-only suffix and cannot be
        // read again until the current token has overwritten its row.
        transfer(true);
        std::copy_n(ids,2,path.recent);
        for(auto *q:attention)q->position=pending.first;
        image.reset();
    }
    void report(std::ostream &out)const{
        const auto u=usage();
        out<<"hybrid_cache positions="<<u.positions<<" capacity="<<u.capacity
           <<" horizon="<<horizon<<" kv_reserved="<<u.kv_reserved<<" kv_live="<<u.kv_live
           <<" recurrent="<<u.recurrent<<" checkpoint="<<u.checkpoint
           <<" snapshot_active="<<int(bool(image))<<"\n";
    }
};
}}
