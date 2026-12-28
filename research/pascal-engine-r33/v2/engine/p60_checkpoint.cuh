#pragma once
#include "p60_text_span.cuh"
#include "p60_checkpoint_types.hpp"
namespace p60 {
// A single live text decoder and its original, append-only KV allocations.
// This class is only a storage API. It never selects tokens or invokes step().
class DecoderCheckpoint {
    struct Part {void *live;size_t offset,bytes;};
    std::vector<DecoderBlock*> blocks;
    std::vector<Part> parts;
    std::unique_ptr<Storage> buffer;
    ValidationRange span{};
    size_t extent=0;
    void require_position(int position)const{
        for(auto *b:blocks)require(b->tokens()==position,"misaligned decoder positions");
    }
    void save_region(const Storage &s){
        if(!s.p)return;
        require(s.bytes<=SIZE_MAX-extent,"decoder snapshot extent");
        parts.push_back({s.p,extent,s.bytes});
        extent+=s.bytes;
    }
    void transfer(bool restore){
        const auto &lane=blocks.front()->main;
        lane.select();
        for(auto &s:parts){
            void *held=buffer->get<char>(s.offset);
            check(cudaMemcpyAsync(restore?s.live:held,restore?held:s.live,s.bytes,cudaMemcpyDeviceToDevice,lane.stream));
        }
        check(cudaStreamSynchronize(lane.stream));
    }
public:
    // The bound blocks must outlive this object. A caller serializes its
    // own requests. No hot-path allocation is made by an ordinary decoder.
    DecoderCheckpoint(DecoderBlock &initial,TextSpan &tail){
        blocks.push_back(&initial);
        for(auto &s:tail.stages){
            require(bool(s->block),"unbound text state");
            blocks.push_back(s->block.get());
        }
        for(auto *b:blocks){
            require(b->main.stream==initial.main.stream && b->d==initial.d &&
                    b->m.length==initial.m.length,"different checkpoint domains");
            save_region(b->position);
            if(b->recurrent){
                save_region(b->state);
                save_region(b->text_gdn.history);
            }
        }
        save_region(blocks.back()->result);
    }
    DecoderCheckpoint(const DecoderCheckpoint&)=delete;
    DecoderCheckpoint& operator=(const DecoderCheckpoint&)=delete;
    StateUsage usage()const{
        StateUsage u;
        u.positions=blocks.front()->tokens();
        require_position(u.positions);
        u.capacity=blocks.front()->m.length;
        for(const auto *b:blocks){
            if(b->recurrent)u.recurrent+=b->state.bytes+b->text_gdn.history.bytes;
            else{
                u.kv_reserved+=b->history.backing.bytes;
                u.kv_live+=b->history.layout.live_bytes(u.positions);
            }
        }
        u.checkpoint=extent;
        return u;
    }
    ValidationRange range(int count)const{
        const auto s=usage();
        require(count>0 && count<=s.capacity-s.positions,"validation range outside cache");
        return {s.positions,s.positions+count,s.capacity};
    }
    ValidationRange save(int count){
        require(!buffer,"checkpoint already in use");
        span=range(count);
        buffer=std::make_unique<Storage>();
        try{
            buffer->reserve(blocks.front()->d,extent);
            transfer(false);
        }catch(...){buffer.reset();throw;}
        return span;
    }
    void commit(){
        require(bool(buffer),"no active checkpoint");
        const auto now=usage();
        require(now.positions>=span.first && now.positions<=span.limit,"checkpoint range exceeded");
        buffer.reset();
    }
    void restore(){
        require(bool(buffer),"no active checkpoint");
        // The prefix was never overwritten. Every following step appends
        // the current K,V before reading through that position and cannot
        // see a stale suffix beyond its own position.
        transfer(true);
        for(auto *b:blocks)b->pos=span.first;
        buffer.reset();
    }
};
}
