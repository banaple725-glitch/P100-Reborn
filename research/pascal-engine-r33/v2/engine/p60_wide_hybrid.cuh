#pragma once
#include "p60_ple.cuh"
#include "p60_panel_fir.cuh"
#include "p60_wide_gdn.cuh"
#include "p60_grouped_prompt.cuh"
#include "p60_word_plan.cuh"

namespace p60 {namespace hc {namespace wide {
static __global__ void gather_words(const half *w,const int *ids,half *out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    out[i]=w[size_t(ids[i/2048])*2048+i%2048];
}
static __global__ void split_words(const half *words,float *out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    out[i]=__half2float(words[i/8192*2048+i%2048]);
}
// All cross-device edges pass through the CPU. The page can be reused
// after the receiving stream consumes the transfer.
struct Relay {
    Storage page;
    explicit Relay(size_t bytes){page.reserve(-1,bytes);}
    void send(const Lane &src,const void *x,const Lane &dst,void *y,size_t bytes){
        require(bytes<=page.bytes,"panel relay size");
        src.select();
        check(cudaMemcpyAsync(page.p,x,bytes,cudaMemcpyDeviceToHost,src.stream));
        check(cudaStreamSynchronize(src.stream));
        dst.select();
        check(cudaMemcpyAsync(y,page.p,bytes,cudaMemcpyHostToDevice,dst.stream));
        check(cudaStreamSynchronize(dst.stream));
    }
};
static __global__ void qvk_rows(const float *planes,float *interleaved,int n){
    int t=blockIdx.x/36,j=blockIdx.x%36*256+threadIdx.x;
    int k=j<8192?0:j<8704?8192:8704;
    int width=k?512:8192;
    interleaved[t*9216+j]=planes[k*n+t*width+j-k];
}
struct SparseRows {
    Storage source,send,received,post,gated;
    const Lane &owner;
    sparse::TilePrompt tiles;
    SparseRows(const Lane &l,const Lane &producer,int n,int capacity):
         owner(l),tiles(l,capacity,n){
        source.reserve(producer.device,4ull*9216*n);
        send.reserve(producer.device,4ull*(9216+128+512)*n);
        received.reserve(l.device,send.bytes);
        post.reserve(l.device,2ull*4096*n);
        gated.reserve(producer.device,post.bytes);
    }
    void apply(Planes &p,sparse::Layer &layer,const Storage *w,Relay &relay,bool mix){
        auto &product=p.gemm;
        const auto &l=product.lane;
        const int n=p.columns;
        l.select();
        const auto *in=product.pack(p.mixed.get<float>(),2048*n);
        product.project(w[6].get<half>(),in,source.get<float>(),8192,n,2048);
        product.project(w[7].get<half>(),in,source.get<float>()+8192*n,512,n,2048);
        product.project(w[8].get<half>(),in,source.get<float>()+8704*n,512,n,2048);
        qvk_rows<<<36*n,256,0,l.stream>>>(source.get<float>(),send.get<float>(),n);
        product.project(w[0].get<half>(),in,send.get<float>()+9216*n,128,n,2048);
        product.project(w[1].get<half>(),in,send.get<float>()+9344*n,512,n,2048);
        require(layer.cache_lane().device==owner.device && layer.cache_lane().stream==owner.stream,
            "QSA cache requires the bound stream");
        relay.send(l,send.p,owner,received.p,send.bytes);
        const auto *base=received.get<float>();
        for(int t=0;t<n;++t){
            sparse::ProjectedToken token{base+9216*t,base+9216*n+128*t,base+9344*n+512*t,post.get<half>()+4096*t};
            layer.panel_step(token,tiles,mix);
        }
        // No result or output projection is live on the last history-only
        // layer. The cache lane orders subsequent writes and reads.
        if(!mix){l.select();return;}
        relay.send(owner,post.p,l,gated.p,gated.bytes);
        product.project(w[9].get<half>(),gated.get<half>(),p.branch.get<float>(),2048,n,4096);
    }
};
struct Loader {
    std::ifstream &file;
    int d;
    size_t total=0;
    void get(Storage &b,size_t offset,size_t bytes){
        auto page=tensor<char>(file,offset,bytes);
        b.reserve(d,bytes);b.put(page.data(),bytes);
        total+=bytes;
    }
    void get(Storage &b,const void *x,size_t bytes){
        require(x!=nullptr,"unavailable prefill weight");
        b.reserve(d,bytes);b.put(x,bytes);
        total+=bytes;
    }
};
struct Front {
    Storage attn[3],ffn[3],state[10],router,shared,gate;
    Front(Loader &loader,const HybridBlock &layer,FileBank &file){
        const auto &pos=layer.positions;
        const size_t hc[]={8192*4,8192*260*2,8192*256*2};
        for(int i=0;i<3;++i){
            loader.get(attn[i],pos.attn[i],hc[i]);
            loader.get(ffn[i],pos.ffn[i],hc[i]);
        }
        if(layer.attention){
            for(int j:{0,1,6,7,8,9}){
                const int rows=j==0?128:j==6?8192:j==9?4096:512;
                loader.get(state[j],pos.qsa[j],4096ull*rows);
            }
        }else{
            constexpr size_t sizes[]={2*12288*2048,2*64*2048,8192*16,32*4,32*4,128*4,2048*4096*2};
            for(int i=0;i<7;++i)loader.get(state[i],pos.gdn[i],sizes[i]);
        }
        auto src=file.view();auto &m=file.spec();
        require(m.native_branches && m.activation==Act::Silu && m.route.native() && m.shared_sigmoid,
                "unavailable hybrid prompt FFN");
        loader.get(router,src.router_f32,4ull*m.hidden*m.route.experts);
        loader.get(shared,src.shared,m.bank_bytes(m.shared_width));
        loader.get(gate,src.shared_gate_f32,4ull*m.hidden);
    }
};
struct WordRows {
    Storage indices,packed,token,host,rows,key,value,ctrl[6],history,active,normalized;
    panel::CausalRows<3,4> fir;
    bool short_lanes;
    WordRows(Loader &loader,const Lane &l,const PleConfig &cfg,int n):
          fir(loader.d,8192,n,std::getenv("P60_TRACE_BOUNDARIES")!=nullptr){
        int sm=0;
        check(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,loader.d));
        short_lanes=4*n>=2*sm;
        indices.reserve(l.device,4ull*n);packed.reserve(l.device,4096ull*n);
        token.reserve(loader.d,packed.bytes);
        host.reserve(-1,packed.bytes);rows.reserve(loader.d,packed.bytes);
        key.reserve(loader.d,32768ull*n);value.reserve(loader.d,8192ull*n);
        constexpr size_t bytes[]={8192*4096,2048*4096,32768,32768,32768,65536};
        for(int j=0;j<6;++j)loader.get(ctrl[j],cfg.matrix[j],bytes[j]);
        history.reserve(loader.d,9*32768);active.reserve(loader.d,32768ull*n);normalized.reserve(loader.d,32768ull*n);
    }
    void begin(Planes &p,const Lane &l,const int *ids,const half *w,TokenPath &path,Relay &r){
        const int n=p.columns;
        const auto &worker=p.gemm.lane;
        indices.put(ids,4ull*n);
        gather_words<<<8*n,256,0,l.stream>>>(w,indices.get<int>(),packed.get<half>());
        r.send(l,packed.p,worker,token.p,packed.bytes);
        split_words<<<32*n,256,0,worker.stream>>>(token.get<half>(),p.residual.get<float>());
        for(int i=0;i<n;++i)path.gather(ids[i],host.get<char>(4096*i));
        check(cudaMemcpyAsync(rows.p,host.p,host.bytes,cudaMemcpyHostToDevice,worker.stream));
        p.gemm.project(ctrl[0].get<half>(),rows.get<half>(),key.get<float>(),8192,n,2048);
        p.gemm.project(ctrl[1].get<half>(),rows.get<half>(),value.get<float>(),2048,n,2048);
    }
    void apply(Planes &p,TokenPath &path,Relay &r,BoundaryTrace *trace,int layer,int offset){
        path.export_window(r.page.p,history.bytes);
        const auto &worker=p.gemm.lane;
        worker.select();auto s=worker.stream;
        check(cudaMemcpyAsync(history.p,r.page.p,history.bytes,cudaMemcpyHostToDevice,s));
        auto score=short_lanes?ple_score<true,128>:ple_score<true>;
        score<<<4*p.columns,512,0,s>>>(key.get<float4>(),value.get<float4>(),p.residual.get<float4>(),
                 ctrl[2].get<float4>(),ctrl[3].get<float4>(),ctrl[4].get<float4>(),
                 active.get<float4>(),normalized.get<float4>(),p.eps);
        const auto *last=fir.apply(p.gemm,history.get<float>(),normalized.get<float>(),ctrl[5].get<half>(),
                                   active.get<float>(),p.residual.get<float>());
        if(trace && trace->active(offset))
            trace->save(worker,layer,offset,"words",{{"gated",active.p,active.bytes},
                      {"activated",fir.activation().p,fir.activation().bytes},{"state",last,history.bytes}});
        check(cudaMemcpyAsync(r.page.p,last,history.bytes,cudaMemcpyDeviceToHost,s));
        check(cudaStreamSynchronize(s));
        path.import_window(r.page.p,history.bytes);
        worker.select();
    }
};
inline int select_front(const std::vector<Device> &cards,int width,int stages,int attention){
    // Temporary resident, unstriped matrix copies and a single shared
    // panel workspace. The decode bank and its cache stay allocated.
    uint64_t resident=uint64_t(stages)*(2*(32768ull+8192ull*516*2)+8ull*1024*1024+8192)
        +uint64_t(stages-attention)*(68ull<<20)+uint64_t(attention)*(55ull<<20)+(42ull<<20);
    uint64_t demand=resident+uint64_t(width)*1024*1024+(256ull<<20);
    int best=-1;
    size_t most=0;
    for(auto &card:cards){
        if(card.cc!=60)continue;
        size_t free=0,total=0;
        check(cudaSetDevice(card.id));check(cudaMemGetInfo(&free,&total));
        if(free>=demand && free>most){best=card.id;most=free;}
    }
    require(best>=0,"no free SM60 device for a wide resident projection bank");
    return best;
}
struct Prefix {
    Lane worker;
    panel::Product product;
    Planes p;
    Field field;
    Relay relay;
    panel::GroupedPrompt routed;
    std::unique_ptr<SparseRows> sparse;
    std::unique_ptr<WordRows> words;
    std::vector<std::unique_ptr<Front>> layers;
    using Blocks=std::vector<std::unique_ptr<HybridBlock>>;
    Prefix(const char *model,const std::string &path,std::ifstream &file,const std::vector<Device> &cards,
           const Blocks &blocks,const PleConfig &ple,int width,float eps,std::ostream &plan):
         worker(select_front(cards,width,int(blocks.size()),int(std::count_if(blocks.begin(),blocks.end(),
                [](const auto &b){return bool(b->attention);})))),product(worker,width,8192,12288),
         p(product,width,eps),field(worker,width),relay(std::max<size_t>(Field::bytes,4ull*width*9856)),
         routed(product,width,blocks.front()->expert->spec().hidden,blocks.front()->expert->spec().intermediate,
               blocks.front()->expert->spec().shared_width,blocks.front()->expert->spec().route,blocks.front()->expert->grouped_views()){
        Loader loader{file,worker.device};
        for(int i=0;i<int(blocks.size());++i){
            auto &block=*blocks[i];
            FileBank bank(model,(path+(i?"/stage-"+std::to_string(i)+".map":"/layer.map")).c_str());
            layers.emplace_back(new Front(loader,block,bank));
            if(block.attention && !sparse)sparse=std::make_unique<SparseRows>(block.lane(),worker,width,block.attention->capacity());
        }
        words=std::make_unique<WordRows>(loader,blocks.front()->lane(),ple,width);
        plan<<"panel_bank device="<<worker.device<<" width="<<width<<" layers="<<layers.size()
            <<" resident_copy="<<loader.total<<" kv_parts="<<(sparse?sparse->tiles.parts:0)<<"\n";
    }
    void recurrent(HybridBlock &b,const Storage *w){
        static_assert(Field::bytes==Recurrent::StateBytes);
        if(b.four)b.four->export_state(relay.page.p,field.bytes);
        else b.core->export_state(relay.page.p,field.bytes);
        worker.select();
        check(cudaMemcpyAsync(field.state.p,relay.page.p,field.bytes,cudaMemcpyHostToDevice,worker.stream));
        field.forward(p,w[0].get<half>(),w[1].get<half>(),w[2].get<float4>(),w[3].get<float>(),
                      w[4].get<float>(),w[5].get<float4>(),w[6].get<half>());
        check(cudaMemcpyAsync(relay.page.p,field.state.p,field.bytes,cudaMemcpyDeviceToHost,worker.stream));
        check(cudaStreamSynchronize(worker.stream));
        if(b.four)b.four->import_state(relay.page.p,field.bytes);
        else b.core->import_state(relay.page.p,field.bytes);
        worker.select();
    }
    void advance(const Blocks &blocks,const BlockFlow::Schedule &execution,TokenPath &input,const int *ids,const half *table,
                 int offset,BoundaryTrace *trace){
        words->begin(p,blocks.front()->lane(),ids,table,input,relay);
        for(const auto &step:execution.blocks){
            const int i=step.index;
            auto &b=*blocks[i];auto &f=*layers[i];
            if(step.input)words->apply(p,input,relay,trace,i,offset);
            auto planes=[&](const Storage *weights,const char *tag){
                p.combine(weights[0].get<float>(),weights[1].get<half>(),weights[2].get<half>());
                if(trace && trace->active(offset)){
                    const auto all=std::string("panel-")+tag;
                    trace->save(worker,i,offset,all.c_str(),{{"normal",p.normal.p,p.normal.bytes},
                                    {"mixed",p.mixed.p,p.mixed.bytes}});
                }
                if(trace)for(int j:{0,p.columns/2,p.columns-1})if(trace->active(offset+j)){
                    trace->save(worker,i,offset+j,tag,{{"normal",p.normal.get<float>()+8192*j,8192*4},
                            {"mixed",p.mixed.get<float>()+2048*j,2048*4}});
                }
            };
            planes(f.attn,"attn");
            if(b.attention){
                sparse->apply(p,*b.attention,f.state,relay,step.mix);
                if(trace && trace->active(offset))
                    trace->save(worker,i,offset,"sparse",{{"projections",sparse->send.p,sparse->send.bytes},
                      {"gated",sparse->gated.p,sparse->gated.bytes},{"mix",p.branch.p,p.branch.bytes}});
            }
            else recurrent(b,f.state);
            if(!step.experts)continue;
            p.add();
            planes(f.ffn,"ffn");
            const auto &m=step.ffn.matrix;
            routed.forward(b.expert->grouped_views(),m.route,f.router.get<float>(),p.mixed.get<float>(),
                           p.branch.get<float>(),p.columns,m.shared_width,f.shared.get<half>(),f.gate.get<float>());
            p.add();
            if(trace && trace->active(offset) && i<8)
                trace->save(worker,i,offset,"wide",{{"result",p.residual.p,p.residual.bytes},
                                   {"feed",p.branch.p,p.branch.bytes}});
        }
        check(cudaStreamSynchronize(worker.stream));
    }
};
}}}

