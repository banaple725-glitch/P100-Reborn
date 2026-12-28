#pragma once
#include "p60_plan.hpp"
#include "p60_block_flow.hpp"
namespace p60 { namespace attention {
// A row owner can compute a sliding layer locally when the preceding
// owner's interval covers every key needed at its left boundary. A
// nonterminal panel must contain complete four-query tiles on each owner.
struct WindowOwnership {
    int participants=0,rows=0,span=0,windows=0;
    size_t parameters=0,ring_bytes=0;
    int full_layers=0,positions=0,mixed_layers=0;
    size_t full_slice=0;
    size_t full_host()const{return 2ull*participants*full_slice*full_layers;}
    // The output decoder already reserves one equal group range per card.
    // Store just the other partitions in the temporary history. DMA still
    // receives the complete panel and is charged at its original size.
    size_t full_history()const{return full_slice?positions/rows*full_slice*full_layers:0;}
    size_t resident_history()const{return full_layers?full_history()/participants:0;}
    size_t replicas()const{return full_history()-resident_history();}
    bool full(int layer,int width)const{return full_layers && !width && layer<mixed_layers;}
    bool live()const{return participants>1;}
    bool covers(int width)const{return live() && width>0 && width<=span;}
    size_t host_bytes()const{return size_t(2)*windows*participants*ring_bytes;}
    size_t offset(int layer_slot,int page,int rank)const{
        require(layer_slot>=0 && layer_slot<windows && page>=0 && page<=1 &&
                rank>=0 && rank<participants,"window exchange page");
        return ((size_t(layer_slot)*2+page)*participants+rank)*ring_bytes;
    }
    template<class Shape>static WindowOwnership choose(const Shape &s,int n,int input,int panel,bool eligible,bool full_owner=false){
        if(!eligible || n<2 || n>16 || !panel || input<panel || panel%(4*n) ||
           s.G%n || s.Q!=8*s.G || s.D!=64 || s.H%4)return {};
        const int local=panel/n;
        int count=0,largest=0,complete=0;
        const int outputs=s.layers-int(!BlockFlow::keep_output());
        for(int l=0;l<s.layers;++l){
            int width=s.windows[l];
            if(width && width<=local){++count;largest=std::max(largest,width);}
            if(!width && full_owner && l<outputs)++complete;
        }
        if(!count && !complete)return {};
        const size_t h=s.H,q=s.head_width(),kv=s.kv_width(),o=q+2*kv;
        const size_t weights=2*h*(o+q)+4*(o+s.Q);
        const size_t bytes=4*largest*kv,active=4*(local+largest-1)*kv;
        if(active+bytes>4ull*panel*s.K*h)return {};
        // Complete panels let each row owner see the real prefix.
        // Short tails always use the authoritative group shards.
        const size_t slice=complete?4*local*kv:0;
        if(slice*n>4ull*panel*s.K*h)return {};
        return {n,local,largest,count,weights*(count+complete),bytes,
                complete,(input/panel)*panel,outputs,slice};
    }
    // Staged requests charge all bytes to their actual root links.
    // A completed tile exchanges one rolling boundary per owner and
    // one final KV shard, or a full all-gather of the real KV interval.
    double transfer_us(int input,double old_per_row,double us_per_byte)const{
        if(!live())return 0.;
        const int panel=rows*participants;
        const double edge=double(ring_bytes)*(2.+1./participants)*us_per_byte;
        const double all=double(full_slice)*(participants+1)*us_per_byte;
        return (input/panel)*(windows*(panel*old_per_row-edge)+full_layers*(panel*old_per_row-all));
    }
};
}} // p60::attention
