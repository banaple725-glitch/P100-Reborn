#pragma once
#include "p60_duplex.cuh"
#include "p60_window_owners.cuh"
namespace p60 { namespace tensor { namespace prompt {
struct Prefill {
    Decoder &d;
    const Shape &s;
    int batch,h,position=0,count=0;
    std::vector<std::unique_ptr<Scratch>> work;
    Storage message,returns,uploaded;
    std::vector<std::unique_ptr<Lane>> arrivals;
    float *cpu=nullptr;
    size_t vector_bytes=0;
    bool paired,rolling_paired;
    const bool compact=d.plan.staging.compact;
    const bool early_mix=d.plan.staging.mixers;
    const bool home_first=enabled("P60_TENSOR_HOME_FIRST");
    uint64_t paired_stages=0,listed=0;
    const bool directories=enabled("P60_TENSOR_TILE_DIRECTORY");
    const bool early_feed=d.plan.staging.experts;
    const bool slices=d.plan.staging.slices;
    const bool overlap=d.plan.staging.early;
    std::vector<int> wave;
    const bool warp=enabled("P60_TENSOR_WARP_PREFIX");
    const bool reuse=d.plan.staging.reuse;
    const bool exchange=enabled("P60_TENSOR_REGISTER_PREFIX");
    const bool ahead=enabled("P60_TENSOR_KV_AHEAD");
    const bool stride=enabled("P60_TENSOR_RANK_STRIDE");
    const bool quads=enabled("P60_TENSOR_PREFIX_QUADS");
    StageTrace::Mark mark(Scratch &b,const char *key){
        return d.prompt_trace.open(b.lane,key,batch);
    }
    const bool distribute=enabled("P60_TENSOR_ROW_RELAY");
    const int reducers=d.plan.cut.front().fold.team;
    const bool row_owner=d.plan.cut.front().fold.local;
    const bool retained=d.plan.cut.front().fold.retain;
    const bool keep_input=d.plan.cut.front().fold.keep;
    WindowOwners windows;
    relay::OwnedRows owned;
    std::unique_ptr<relay::Duplex> duplex;
    Prefill(Decoder &decoder,int limit):d(decoder),s(d.s),batch(limit),h(s.H),
       paired(decoder.plan.cut.front().history.full!=0),
       rolling_paired(decoder.plan.cut.front().history.sliding!=0),windows(s,d.plan.staging.local){
        require(batch>0 && batch<=4096 && s.E%4==0,"input tile size");
        message.reserve(-1,size_t(batch)*(h*4+sizeof(Rank)*s.K),true);
        returns.reserve(-1,size_t(batch)*h*4*std::max(1,d.n-((distribute || reducers)?0:1)),true);
        for(auto &card:d.cards)work.emplace_back(std::make_unique<Scratch>(*card,batch,h,uploaded));
        if(d.plan.cut.front().fold.duplex){
            require(row_owner && retained && d.attn==d.n,"duplex prefill requires all-card row ownership");
            duplex=std::make_unique<relay::Duplex>(work,overlap || early_feed);
            if(overlap){
                require(!warp && !exchange && !ahead,"choose one causal tile policy");
                for(auto &c:d.cards)wave.push_back(attention::wave_rows(c->id,c->groups,paired,reuse,compact));
            }
        }
        if(d.plan.cut.front().fold.upload && d.n>1){
            require(uploaded.bytes==size_t(batch)*h*4*(d.n-1),"prefix DMA extent");
            if(enabled("P60_TENSOR_PREFILL_ASYNC")){
                require(!distribute,"DMA return and distributed reduction cannot share a page");
                for(int j=1;j<d.n;++j)arrivals.emplace_back(std::make_unique<Lane>(work[0]->lane.device));
            }
        }
        require(!reducers || (reducers>0 && !distribute && !uploaded.p),"conflicting return policies");
        if(distribute){
            for(auto &w:work){
                w->lane.select();w->gather.bind(returns.p,message.p);
            }
        }
        work[0]->lane.select();
        check(cudaHostGetDevicePointer(&cpu,returns.p,0));
    }
    // A private input subspan may reuse the query scratch. Its prior K/V
    // writes have completed on this stream. Rolling attention recopies just
    // the last window-1 keys, including the preceding subspan of this panel.
    bool attend(Scratch &b,Card &c,int layer,bool project,int worker,int start,int count,bool streaming){
        const int position=this->position+start;
        TensorLayer &a=c.layers[layer];
        auto st=b.lane.stream;
        auto qkv=mark(b,"qkv");
        const int skip=project?0:c.q;
        multiply({a.qkv.get<half>()+size_t(skip)*h,b.packet.get<float>()+size_t(start)*h,a.qkv_bias.get<float>()+skip,
                  b.wide.get<float>(),c.rows-skip,h,count},st);
        qkv.close();
        int window=a.kv.layout.window,cap=a.kv.layout.slots();
        auto causal=mark(b,window?"rolling":"global");
        half *k=a.kv.keys.get<half>(),*v=a.kv.values.get<half>();
        int prev=a.kv.layout.previous(position);
        auto gain=attention::Rotation{s.theta,s.factor,s.initial,s.fast,s.slow}.magnitude();
        attention::Prefix ctx{b.wide.get<float>(),b.mid.get<float>(),c.freq.get<float>(),a.sink.get<float>(),
            window?b.ring.get<half>():k,window?b.ring.get<half>(b.ring.bytes/2):v,
            k,v,count,position,prev,window,window?prev+count:cap,c.q/s.D,c.groups,cap,window?rolling_paired:paired,gain,1.f/std::sqrt(float(s.D))};
        if(!project){
            attention::append(ctx,st);
            causal.close();return false;
        }
        if(!streaming && overlap && duplex && !window && count>=2*wave.at(worker)){
            int split=std::max(1,(count*2/3)/wave.at(worker))*wave.at(worker);
            // All QKV rows originate from this panel. A suffix uses
            // the absolute cursor and sees every preceding K/V row.
            for(int part=0;part<2;++part){
                int first=part?split:0,end=part?count:split;
                auto segment=ctx;
                segment.qkv+=size_t(first)*c.rows;
                segment.out+=size_t(first)*c.q;
                segment.position+=first;segment.before+=first;segment.count=end-first;
                attention::prefill(segment,st,false,false,false,reuse,compact);
                multiply({a.output.get<half>(),segment.out,nullptr,b.sum.get<float>()+size_t(first)*h,
                          h,c.q,segment.count},st);
                duplex->send_prefix(owned,returns,worker,b.sum.p,b.lane,first,end);
            }
            causal.close();
            return true;
        }
        attention::prefill(ctx,st,warp,ahead,exchange,reuse,compact);
        causal.close();
        auto output=mark(b,"o_proj");
        multiply({a.output.get<half>(),b.mid.get<float>(),nullptr,b.sum.get<float>()+size_t(start)*h,h,c.q,count},st);
        output.close();return false;
    }
    void feed(Scratch &b,Card &c,int layer,int first,int rows){
        auto &a=c.layers[layer];
        auto st=b.lane.stream;
        int w=c.width,e=c.part.expert.size,f=c.part.expert.start;
        Rank *chosen=b.packet.get<Rank>(vector_bytes)+size_t(first)*s.K;
        auto *order=b.order.get<int>();
        const int span=stride?(rows*s.K+s.E-1)/s.E:0;
        auto gate=mark(b,"gate");
        const auto route=moe::PromptExperts::lower(h,d.mlp.route,rows,
                d.channels?moe::Result::ChannelSum:moe::Result::ExpertSum);
        route.index(chosen,order,b.order.bytes,f,e,st);
        const auto params=d.mlp.gate;
        const int pair=c.part.projection.pair;
        Panel up{a.gate.get<half>(),b.packet.get<float>()+size_t(first)*h,a.gate_bias.get<float>(),
                 pair?b.mid.get<float>():b.wide.get<float>(),2*w,h,rows,order,s.K,s.K,params};
        if(directories && route.tile_limit(rows,s.K,e)<=65535){
            up.tiles=route.directory(order,b.order.bytes,e,st);
            ++listed;
        }
        if(pair==2)multiply<2>(up,st,e,span);
        else if(pair==1)multiply<1>(up,st,e,span);
        else{
            multiply(up,st,e,span);
            int total=rows*s.K*w;
            silu<<<(total+255)/256,256,0,st>>>(b.wide.get<float2>(),b.mid.get<float>(),total,
                                               params.alpha,params.limit,params.offset,chosen,w,f,e,s.E);
        }
        gate.close();
        auto down=mark(b,"down");
        multiply({a.down.get<half>(),b.mid.get<float>(),a.down_bias.p?a.down_bias.get<float>():nullptr,
                  b.partial.get<float>(),h,w,rows,order,s.K,1,{},up.tiles},st,e,span);
        route.collect(st,chosen,b.partial.get<float>(),b.sum.get<float>()+size_t(first)*h,f,e);
        down.close();
    }
    void prepare(size_t j,int layer,int rows,bool attention,size_t offset=0){
        auto &b=*work[j];auto &owner=*d.cards[j];auto &a=owner.layers[layer];
        auto st=b.lane.stream;
        auto *x=b.hidden.get<float>();
        auto *dest=b.packet.get<float>(offset);
        norm<<<rows,256,0,st>>>(x,(attention?a.pre:a.post).get<float>(),dest,h,s.epsilon);
        if(!attention){
            router_score<<<rows*(s.E/4),128,0,st>>>(a.router.get<half>(),dest,
                a.router_bias.get<float>(),b.score.get<float>(),h,s.E);
            d.selector.issue(b.score.get<float>(),owner.slots.get<Slot>(),
                             b.packet.get<Rank>(vector_bytes),st,nullptr,rows);
        }
    }
    void stage(int layer,bool attention,bool project=true){
        Scratch &b=*work[0];Card &owner=*d.cards[0];auto &a=owner.layers[layer];
        b.lane.select();
        cudaStream_t st=b.lane.stream;
        int participants=attention?d.attn:d.n;
        bool split=distribute && participants>2 && relay::ReturnShape::accepts(h,participants) && count*h/4>=participants;
        const bool stripe=reducers && participants>1 && h%4==0;
        auto *x=b.hidden.get<float>();
        auto whole=mark(b,attention?(d.input.at(layer).window?"rolling_total":"global_total"):"moe_total");
        auto request=mark(b,attention?"attention_input":"routed_input");
        const size_t rank_bytes=attention?0:s.K*sizeof(Rank);
        const size_t payload=vector_bytes+count*rank_bytes;
        if(row_owner){
            owned.publish(work,message,rank_bytes,keep_input,[&](size_t j,int rows,size_t off){prepare(j,layer,rows,attention,off);});
        }else{
            prepare(0,layer,count,attention);
            if(participants>1){
                check(cudaMemcpyAsync(message.p,b.packet.p,payload,cudaMemcpyDeviceToHost,st));
                b.lane.publish();
            }
        }
        request.close();
        auto branches=mark(b,attention?"attention_branches":"expert_branches");
        const bool sliced=slices && duplex && keep_input && !attention && count>=512;
        const int chunk=div_up(count,64)*32;
        size_t private_bytes=0;
        if(sliced && early_feed){
            const size_t span=size_t(chunk)*s.K*owned.step;
            const size_t inbox=size_t(div_up(count,participants))*participants*owned.step;
            if(span+inbox<=b.partial.bytes)private_bytes=span;
        }
        const bool together=home_first && private_bytes && chunk*2==count &&
                            !(participants%2) && count%participants==0;
        paired_stages+=together;
        for(int j=0;j<participants;j++){
            auto &w=*work[j];
            auto &c=*d.cards[j];
            if(j){w.lane.select();w.lane.wait(b.lane);}
            if(early_mix && attention && project && duplex && keep_input && count>=512){
                const bool rolling=d.input.at(layer).window!=0;
                int width=rolling?chunk:wave.at(j);
                if(rolling || count>=2*width){
                    // Preserve contiguous four-query tiles. On a full layer
                    // choose a complete hardware wave to avoid empty SMs.
                    width=rolling?chunk:(count/(2*width))*width;
                    require(width>0 && !(width%4),"causal stream extent");
                    duplex->consume(owned,message,w.packet,b.lane,w.lane,j,width,0,
                        [&](int first,int rows){
                            attend(w,c,layer,true,j,first,rows,true);
                            duplex->send_prefix(owned,returns,j,w.sum.p,w.lane,first,first+rows);
                        });
                    continue;
                }
            }
            if(sliced){
                const bool reverse=together && j>=participants/2;
                duplex->consume(owned,message,w.packet,b.lane,w.lane,j,chunk,count*rank_bytes,
                    [&](int first,int rows){
                        feed(w,c,layer,first,rows);
                        if(private_bytes)duplex->send_prefix(owned,returns,j,w.sum.p,w.lane,first,first+rows,reverse);
                    },reverse);
                if(private_bytes)continue;
            }else{
                if(j || row_owner){
                    auto received=mark(w,"worker_in");
                    if(keep_input)owned.receive(message,w.packet,j,payload,w.lane.stream);
                    else check(cudaMemcpyAsync(w.packet.p,message.p,payload,cudaMemcpyHostToDevice,w.lane.stream));
                    received.close();
                }
                if(attention){if(attend(w,c,layer,project,j,0,count,false))continue;}
                else feed(w,c,layer,0,count);
            }
            if(!project){
                if(j)w.lane.publish();
                continue;
            }
            if(j || split || stripe){
                auto reply=mark(w,"worker_back");
                const int part=(split || stripe)?j:j-1;
                if(duplex)duplex->send(owned,returns,j,w.sum.p,w.lane);
                else if(retained)owned.send(returns,j,w.sum.p,w.lane.stream);
                else check(cudaMemcpyAsync(returns.get<float>()+size_t(part)*batch*h,w.sum.p,vector_bytes,
                         cudaMemcpyDeviceToHost,w.lane.stream));
                reply.close();
                if(j && !duplex)w.lane.publish();
            }
        }
        b.lane.select();
        if(!project){
            for(int j=1;j<participants;++j)b.lane.wait(work[j]->lane);
            branches.close();whole.close();
            check(cudaGetLastError());return;
        }
        if(arrivals.empty()){
            if(!duplex)for(int j=1;j<participants;++j)b.lane.wait(work[j]->lane);
        }else{
            collect_pages({},b.lane,participants-1,
                [&](size_t j)->const Lane&{return work[j+1]->lane;},
                [&](size_t j)->const Lane&{return *arrivals[j];},
                [&](size_t j,const Lane &to){
                    size_t off=size_t(batch)*h*j;
                    check(cudaMemcpyAsync(uploaded.get<float>()+off,returns.get<float>()+off,
                                    vector_bytes,cudaMemcpyHostToDevice,to.stream));
                });
        }
        branches.close();
        auto result=mark(b,attention?"attention_return":"expert_return");
        const float *bias=attention?a.output_bias.get<float>():nullptr;
        const float *join=arrivals.empty()?cpu:uploaded.get<float>();
        if(uploaded.p && participants>1 && arrivals.empty()){
            auto upload=mark(b,"copy_partials");
            size_t stride=size_t(batch)*h*4;
            if(vector_bytes==stride)check(cudaMemcpyAsync(uploaded.p,returns.p,stride*(participants-1),cudaMemcpyHostToDevice,st));
            else check(cudaMemcpy2DAsync(uploaded.p,stride,returns.p,stride,vector_bytes,participants-1,cudaMemcpyHostToDevice,st));
            join=uploaded.get<float>();
            upload.close();
        }
        if(row_owner){
            auto offset=[&](size_t j){return attention?d.cards[j]->layers[layer].output_bias.get<float>():nullptr;};
            if(duplex)duplex->complete(owned,work,returns,offset,private_bytes,together);
            else owned.fold(work,returns,[&](size_t j,int rows){
                auto &w=*work[j];
                add<<<div_up(rows*h,256),256,0,w.lane.stream>>>(w.hidden.get<float>(),w.sum.get<float>(),
                    nullptr,offset(j),h,batch*h,rows,1);
            },offset,retained);
        }else if(stripe){
            // Every branch has returned, so both its expert scratch and
            // the outgoing CPU activation page are now free for reuse.
            relay::collect_stripes(work,returns,message,participants,reducers,count*h/4,batch*h/4);
            add<<<(count*h+255)/256,256,0,st>>>(x,b.sum.get<float>(),nullptr,bias,h,batch*h,count,1);
        }else if(split){
            // The sending page can be reused because every reader has
            // completed its input copy AND returned its partial. Record an
            // aggregate data-ready event before any GPU starts reducing.
            b.lane.publish();
            const int items=count*h/4;
            for(int j=0;j<participants;++j){
                auto &w=*work[j];
                int begin=items*j/participants,end=items*(j+1)/participants;
                if(j){w.lane.select();w.lane.wait(b.lane);}
                relay::ReturnShape::sources(participants,[&](auto bound){
                    relay::ordered_rows<decltype(bound)::value><<<(end-begin+127)/128,128,0,w.lane.stream>>>(
                        w.gather,w.sum.get<float4>(),batch*h/4,participants,j,begin,end);
                });
                if(j)w.lane.publish();
            }
            b.lane.select();
            for(int j=1;j<participants;++j)b.lane.wait(work[j]->lane);
            relay::add_rows<<<(items+127)/128,128,0,st>>>(x,b.gather.combined,bias,h/4,items);
        }else if(quads && relay::ReturnShape::accepts(h,participants)){
            relay::receive<false>(x,b.sum.get<float>(),join,bias,h,batch*h,count,participants,st);
        }else{
            add<<<(count*h+255)/256,256,0,st>>>(x,b.sum.get<float>(),join,bias,h,batch*h,count,participants);
        }
        result.close();whole.close();
        check(cudaGetLastError());
    }
    void apply(const InputPlan &panels){
        const int end=panels.batched;
        auto &b=*work[0];auto &c=*d.cards[0];
        b.lane.select();
        int next=4096;
        const int committed=panels.submit(false,[&](InputPlan::Batch tile){
            position=tile.offset;count=tile.count;
            vector_bytes=size_t(count)*h*4;
            const bool profile=d.tape.profile && count==batch;
            if(profile)d.prompt_trace.start(tile.ordinal);
            gather<<<dim3((h+255)/256,count),256,0,b.lane.stream>>>(c.prompt.get<int>()+position,c.tables.get<half>(),
                     b.hidden.get<float>(),h);
            if(row_owner){
                owned.compile(d.n,batch,count,h);
                owned.seed(work,returns);
            }
            for(const auto &block:d.input.blocks){
                if(!block.mix || !windows.run(*this,block.index))
                    stage(block.index,true,block.mix);
                if(block.experts)stage(block.index,false);
            }
            if(row_owner && d.input.blocks.back().feed){
                for(int j=1;j<d.n;++j){work[j]->lane.select();work[j]->lane.publish();}
                owned.collect(work);
            }
            if(profile)d.prompt_trace.collect(b.lane);
            if(position+count>=next){
                check(cudaStreamSynchronize(b.lane.stream));
                std::cout<<"PREFILL "<<position+count<<"/"<<end+1<<std::endl;
                next+=4096;
            }
        });
        check(cudaStreamSynchronize(b.lane.stream));
        c.cursor.put(&committed,sizeof(committed));
    }
};
}}} // p60::tensor::prompt

