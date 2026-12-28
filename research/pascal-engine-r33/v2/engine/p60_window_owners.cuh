#pragma once
#include "p60_tensor_decoder.cuh"
#include "p60_window_ownership.hpp"
#include "p60_prompt_matrix.cuh"
#include "p60_prompt_window.cuh"
#include "p60_relay_rows.cuh"
namespace p60 { namespace tensor { namespace prompt {
struct Scratch {
    Lane lane;
    relay::Gather gather;
    Storage arena,packet,wide,mid,partial,sum,order,ring,hidden,score;
    Storage prefix_kv;
    size_t bytes=0;
    explicit Scratch(Card &c,int size,int hidden_width,Storage &upload):lane(c.id){
        arena.materialize(c.id,c.part.prefix,{&packet,&wide,&mid,&partial,&sum,&order,&ring,&hidden,&score,
                                               c.index?nullptr:&upload});
        const size_t mirror=c.part.local_window.replicas();
        if(mirror)prefix_kv.reserve(c.id,mirror);
        bytes=arena.bytes+mirror;
        require(sum.bytes==4ull*size*hidden_width,
                "incorrect prompt tile size");
    }
};
// A single projection contributes [K,V][group][local position][64].
// Install each immutable FP16 key and value exactly once. Resident
// destination planes survive the last full panel and serve the decoder.
static __global__ void install_prefix(const uint4 *src,uint4 *full_k,uint4 *full_v,
        uint4 *own_k,uint4 *own_v,int rows,int position,int pitch,int capacity,attention::GroupHistory view){
    const int g=blockIdx.y,b=blockIdx.z,i=128*blockIdx.x+threadIdx.x;
    if(i>=rows*8)return;
    const size_t plane=size_t(gridDim.y)*rows*8;
    const auto *base=src+(2*b*plane+g*rows*8+i);
    const auto slot=view.at(g);
    const size_t dest=(size_t(slot.index)*(slot.local?capacity:pitch)+position+b*rows)*8+i;
    (slot.local?own_k:full_k)[dest]=base[0];
    (slot.local?own_v:full_v)[dest]=base[plane];
}
// Independent sliding attention on consecutive intervals. Boundary format
// is the actual FP16 circular KV layout. Consume the preceding owner's
// complete terminal window, read only the causally visible rows, then
// install the terminal owner's state on the ordinary generation shards.
struct WindowOwners {
    attention::WindowOwnership plan;
    Storage pages,full_pages;
    uint64_t full_calls=0,full_down=0,full_up=0;
    std::vector<int> slots;
    uint64_t calls=0,rows=0,download=0,upload=0;
    WindowOwners(const Shape &s,const attention::WindowOwnership &p):plan(p){
        if(!p.live())return;
        int n=0,m=0;
        for(int l=0;l<s.layers;++l){
            int w=s.windows[l];
            slots.push_back(p.covers(w)?n++:p.full(l,w)?m++:-1);
        }
        require(n==p.windows && m==p.full_layers,"attention layer count");
        if(n)pages.reserve(-1,p.host_bytes(),true);
        if(m)full_pages.reserve(-1,p.full_host(),true);
    }
    template<class Pipeline>bool run(Pipeline &x,int layer){
        if(!plan.live() || x.count!=x.batch || x.count!=plan.participants*plan.rows ||
                slots[layer]<0)return false;
        const Shape &s=x.s;
        const int n=plan.participants,h=s.H,q=s.head_width(),kv=s.kv_width(),matrix=q+2*kv;
        const int width=s.windows[layer],stride=plan.rows+std::max(width-1,0),tile=x.position/x.batch;
        const bool full=!width;
        const size_t span=n*plan.full_slice;
        char *panel=full?full_pages.get<char>((2*slots[layer]+(tile&1))*span):nullptr;
        if(full)require(x.position+x.batch<=plan.positions && layer<plan.mixed_layers,"prefix replica capacity");
        const size_t plane=size_t(width)*kv*sizeof(half),stage=size_t(stride)*kv*sizeof(half);
        require(x.d.n==n && x.d.attn==n && x.position==tile*x.batch &&
                x.row_owner && x.duplex && width<=plan.rows && n<=16,"window owner coverage");
        auto edge=[&](int panel,int owner){return pages.get<char>(plan.offset(slots[layer],panel&1,owner));};
        auto prefix=[&](int j){
            Scratch &b=*x.work[j];Card &card=*x.d.cards[j];auto &a=card.layers[layer];
            const int pos=x.position+x.owned.parts[j].first;
            require(x.owned.parts[j].rows==plan.rows && (full?a.kv.layout.slots()>=plan.positions:a.kv.layout.slots()==width) &&
                    card.part.group.start==j*card.groups && card.q*n==q && card.g*n==kv &&
                    b.partial.bytes>=(full?span:2*(plane+stage)) && b.wide.bytes>=4ull*plan.rows*matrix &&
                    b.mid.bytes>=4ull*plan.rows*q && b.sum.bytes>=4ull*plan.rows*n*h,
                    "window owner operands");
            const auto gain=attention::Rotation{s.theta,s.factor,s.initial,s.fast,s.slow}.magnitude();
            return attention::Prefix{b.wide.get<float>(),b.mid.get<float>(),card.freq.get<float>(),a.local.sink.get<float>(),
                b.partial.get<half>(),b.partial.get<half>(stage),
                b.partial.get<half>(2*stage),b.partial.get<half>(2*stage+plane),
                plan.rows,pos,full?0:a.kv.layout.previous(pos),width,stride,s.Q,s.G,width,full?x.paired:x.rolling_paired,gain,
                1.f/std::sqrt(float(s.D))};
        };
        // No output of attention is needed to construct the same
        // layer's keys. Enqueue every current interval before any wait.
        for(int j=0;j<n;++j){
            Scratch &b=*x.work[j];auto &local=x.d.cards[j]->layers[layer].local;
            b.lane.select();
            auto st=b.lane.stream;
            auto mark=x.mark(b,full?"local_prefix_publish":"local_window_publish");
            auto p=prefix(j);
            x.prepare(j,layer,plan.rows,true);
            multiply({local.qkv.template get<half>(),b.packet.get<float>(),local.bias.template get<float>(),
                      p.qkv,matrix,h,plan.rows},st);
            attention::rotate_prefix<<<dim3((s.Q+s.G+3)/4,plan.rows),128,0,st>>>(p);
            if(full){
                check(cudaMemcpyAsync(panel+j*plan.full_slice,p.keys,plan.full_slice,cudaMemcpyDeviceToHost,st));
                full_down+=plan.full_slice;
            }else{
                attention::ring<true><<<dim3((width*8+127)/128,s.G),128,0,st>>>(p);
                check(cudaMemcpyAsync(edge(tile,j),p.ring_k,2*plane,cudaMemcpyDeviceToHost,st));
                download+=2*plane;
            }
            b.lane.publish();
            mark.close();
        }
        for(int j=0;j<n;++j){
            Scratch &b=*x.work[j];Card &card=*x.d.cards[j];auto &a=card.layers[layer];
            b.lane.select();
            auto st=b.lane.stream;
            auto mark=x.mark(b,full?"local_prefix_mix":"local_window_mix");
            auto p=prefix(j);
            if(full){
                // Every record event is enqueued before the first wait.
                // Reuse the rank scratch only after the source transfer.
                for(int r=0;r<n;++r)if(r!=j)b.lane.wait(x.work[r]->lane);
                check(cudaMemcpyAsync(b.partial.p,panel,span,cudaMemcpyHostToDevice,st));
                full_up+=span;
                const size_t page=plan.replicas()/plan.full_layers/2;
                p.keys=b.prefix_kv.get<half>(2*slots[layer]*page);
                p.values=b.prefix_kv.get<half>((2*slots[layer]+1)*page);
                p.stride=plan.positions;p.before=p.position;
                p.capacity=a.kv.layout.slots();
                p.ring_k=a.kv.keys.get<half>();p.ring_v=a.kv.values.get<half>();
                p.resident={card.part.group.start,card.groups};
                install_prefix<<<dim3(div_up(8*plan.rows,128),s.G,n),128,0,st>>>(
                    b.partial.get<uint4>(),reinterpret_cast<uint4*>(p.keys),reinterpret_cast<uint4*>(p.values),
                    a.kv.keys.get<uint4>(),a.kv.values.get<uint4>(),plan.rows,x.position,plan.positions,
                    p.capacity,p.resident);
            }else if(p.before){
                if(j)b.lane.wait(x.work[j-1]->lane);
                // With a nonzero position on owner zero the previous
                // panel has retired through a distributed expert stage.
                // Separate epochs keep both boundaries alive.
                check(cudaMemcpyAsync(p.ring_k,j?edge(tile,j-1):edge(tile-1,n-1),
                                      2*plane,cudaMemcpyHostToDevice,st));
                upload+=2*plane;
                attention::ring<false><<<dim3((p.before*8+127)/128,s.G),128,0,st>>>(p);
            }
            attention::attend_ready(p,st,x.warp,x.ahead,x.exchange,x.reuse,x.compact);
            groups({a.local.output.get<half>(),p.out,nullptr,b.sum.get<float>(),h,card.q,plan.rows},n,st);
            relay::Gather g{b.sum.get<float4>(),b.hidden.get<float4>()};
            const int extent=plan.rows*h/4;
            relay::ordered_rows<16,true,true><<<div_up(extent,128),128,0,st>>>(
                g,b.sum.get<float4>()+j*extent,extent,n,j,0,extent,a.output_bias.get<float4>(),h/4);
            if(full){mark.close();continue;}
            if(j+1<n)b.lane.wait(x.work[n-1]->lane);
            const size_t part=plane/n;
            require(a.kv.keys.bytes==part && a.kv.values.bytes==part,"generation window extent");
            const auto *src=edge(tile,n-1)+j*part;
            check(cudaMemcpyAsync(a.kv.keys.p,src,part,cudaMemcpyHostToDevice,st));
            check(cudaMemcpyAsync(a.kv.values.p,src+plane,part,cudaMemcpyHostToDevice,st));
            upload+=2*part;
            mark.close();
        }
        x.work.front()->lane.select();
        if(full)++full_calls;
        else {++calls;rows+=x.count;}
        return true;
    }
};
}}}
