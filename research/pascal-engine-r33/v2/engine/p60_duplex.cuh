#pragma once
#include "p60_relay_rows.cuh"
namespace p60 {namespace relay {
// Disjoint source/destination slots in one pinned CPU return page.
// Wave i sends j -> (j+i)%N. D2H for wave i+1 can overlap the H2D of
// wave i. A destination uses its own receive stream, then reduces in the
// original source order. No worker issues a device-to-device transfer.
class Duplex {
    struct Receiver {
        Lane ingress;
        std::unique_ptr<Lane> egress;
        cudaEvent_t span=nullptr;
        std::vector<cudaEvent_t> sent;
        Receiver(int device,int count):ingress(device),sent(count){
            for(auto &e:sent)check(cudaEventCreateWithFlags(&e,cudaEventDisableTiming));
        }
        ~Receiver(){
            cudaSetDevice(ingress.device);
            for(auto e:sent)cudaEventDestroy(e);
            if(span)cudaEventDestroy(span);
        }
    };
    std::vector<std::unique_ptr<Receiver>> ring;
public:
    template<class Group>explicit Duplex(const Group &work,bool overlap=false){
        require(work.size()>=2 && work.size()<=16,"duplex group extent");
        for(auto &w:work)ring.emplace_back(new Receiver(w->lane.device,int(work.size())));
        if(overlap)for(auto &port:ring){
            port->egress=std::make_unique<Lane>(port->ingress.device);
            check(cudaEventCreateWithFlags(&port->span,cudaEventDisableTiming));
        }
    }
    // The CPU packet was published by all producers. Reuse the idle
    // return reader during the fan-out. Only one stripe must arrive
    // before launching its independent rows of a matrix product.
    template<class Issue>
    void consume(const OwnedRows &plan,const Storage &host,Storage &packet,
                 const Lane &ready,const Lane &compute,int j,int chunk,
                 size_t rank_bytes,Issue issue,bool reverse=false){
        auto &reader=ring.at(j)->ingress;
        const auto &self=plan.parts.at(j);
        const size_t limit=plan.count*plan.step;
        require(chunk>0 && packet.bytes>=limit+rank_bytes && host.bytes>=limit+rank_bytes,
                "duplex input size");
        reader.wait(ready);
        auto copy=[&](size_t lo,size_t hi){
            if(hi>lo)check(cudaMemcpyAsync(packet.get<char>(lo),host.get<char>(lo),hi-lo,
                                            cudaMemcpyHostToDevice,reader.stream));
        };
        copy(limit,limit+rank_bytes);
        // Only independent expert intervals may be exchanged.
        // Attention always arrives in increasing causal order.
        require(!reverse || (rank_bytes && 2*chunk==plan.count),"independent duplex halves");
        for(int cursor=0;cursor<plan.count;cursor+=chunk){
            const int first=reverse?chunk-cursor:cursor;
            const int rows=std::min(chunk,plan.count-first);
            const size_t lo=first*plan.step,hi=lo+rows*plan.step;
            copy(lo,std::min(hi,self.offset));
            copy(std::max(lo,self.offset+self.bytes),hi);
            reader.publish();
            compute.wait(reader);
            issue(first,rows);
        }
    }
    // Publish only complete recipient spans. All participants use the
    // same page layout, even when the cut falls inside the next span.
    void send_prefix(const OwnedRows &plan,Storage &host,int j,const void *local,
            const Lane &compute,int first,int end,bool reverse=false){
        auto &port=*ring.at(j);
        const int n=int(ring.size());
        require(port.egress && first>=0 && first<end && end<=plan.count,"invalid prefix transfer");
        Lane &out=*port.egress;
        // The compute lane can still be the fanout source for peers.
        // Use a private event here so their later waits do not bind to
        // the new output instead of the original activation.
        check(cudaEventRecord(port.span,compute.stream));
        if(reverse?end==plan.count:!first)check(cudaEventRecord(port.sent[0],compute.stream));
        check(cudaStreamWaitEvent(out.stream,port.span,0));
        for(int i=1;i<n;++i){
            auto &dst=plan.parts[(j+i)%n];
            const int after=dst.first+dst.rows;
            if(!dst.bytes || after<=first || after>end)continue;
            size_t offset=size_t(j)*plan.stride*16+dst.offset;
            check(cudaMemcpyAsync(host.get<char>(offset),static_cast<const char*>(local)+dst.offset,
                                  dst.bytes,cudaMemcpyDeviceToHost,out.stream));
            check(cudaEventRecord(port.sent[i],out.stream));
        }
        if(reverse?!first:end==plan.count){
            out.publish();
            compute.wait(out);
        }
    }
    void send(const OwnedRows &plan,Storage &host,int j,const void *local,const Lane &lane){
        const int n=int(ring.size());
        auto &events=ring.at(j)->sent;
        // One gate protects this worker's reusable attention/expert scratch.
        check(cudaEventRecord(events[0],lane.stream));
        for(int i=1;i<n;++i){
            const auto &dst=plan.parts[(j+i)%n];
            if(!dst.bytes)continue;
            const size_t at=size_t(j)*plan.stride*16+dst.offset;
            check(cudaMemcpyAsync(host.get<char>(at),static_cast<const char*>(local)+dst.offset,dst.bytes,
                                  cudaMemcpyDeviceToHost,lane.stream));
            check(cudaEventRecord(events[i],lane.stream));
        }
    }
    template<class Group,class Bias>
    void complete(const OwnedRows &plan,Group &work,const Storage &host,Bias bias,size_t scratch=0,bool together=false){
        // A pipelined MoE sender is still using the bottom of its
        // partials array for the next microbatch. Its first output
        // event releases only the suffix, never that active prefix.
        const int n=int(ring.size());
        for(int j=0;j<n;++j){
            auto &w=*work[j];
            auto &dest=plan.parts[j];
            if(!dest.bytes)continue;
            auto &receive=ring[j]->ingress;
            receive.select();
            require(scratch<=w.partial.bytes && dest.bytes*n<=w.partial.bytes-scratch,"duplex reduction workspace");
            check(cudaStreamWaitEvent(receive.stream,ring[j]->sent[0],0));
            // Match the actual publication wave, not just rank distance.
            // Every partial is stored at its canonical source offset.
            const int sides=together?2:1;
            for(int part=0;part<sides;++part)for(int i=1;i<n;++i){
                int src=(j+n-i)%n;
                if(together && int((src>=n/2)!=(j>=n/2))!=part)continue;
                check(cudaStreamWaitEvent(receive.stream,ring[src]->sent[i],0));
                const size_t at=size_t(src)*plan.stride*16+dest.offset;
                check(cudaMemcpyAsync(w.partial.template get<char>(scratch+src*dest.bytes),
                      host.get<char>(at),dest.bytes,cudaMemcpyHostToDevice,receive.stream));
            }
            receive.publish();
            w.lane.wait(receive);
            Gather g{w.partial.template get<float4>(scratch),w.hidden.template get<float4>()};
            const int extent=int(dest.bytes/16);
            ordered_rows<16,true,true><<<div_up(extent,128),128,0,w.lane.stream>>>(
                 g,w.sum.template get<float4>(dest.offset),extent,n,j,0,extent,
                 reinterpret_cast<const float4*>(bias(j)),int(plan.step/16));
        }
        // The next all-sender activation publish, or the final block join,
        // fences all readers before any new stage can reuse the host page.
        work.front()->lane.select();
    }
};
}}

