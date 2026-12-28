#pragma once
#include "p60_tensor_bank.cuh"
#include "p60_residual.cuh"
#include <future>
#include "p60_expert_backend.cuh"
#include "p60_matrix_returns.cuh"
#include "p60_branch_plan.cuh"
namespace p60 { namespace tensor {
struct Decoder {
    using Group=GraphProgram::Group;
    const Shape s;
    const Assignment plan;
    BlockFlow flow;
    BlockFlow::Schedule token,input;
    void plan_layers(){
        const auto feed=FeedSpec::routed(mlp,WeightEncoding::MXFP4);
        for(int i=0;i<s.layers;++i)flow.add(s.mixer(i),feed);
        input=flow.compile(BlockFlow::keep_output(),false);
        token=flow.compile(true,false);
    }
    const int n,attn;
    const bool channels;
    const bool direct=enabled("P60_TENSOR_DIRECT_RETURNS"),mapped=enabled("P60_TENSOR_MAP_FRONT"),
               paired=enabled("P60_TENSOR_PAIRED_GATE");
    const int h;
    const LayerSpec mlp=s.mlp();
    const bool warp_rank=(enabled("P60_TENSOR_WARP_RANK") || enabled("P60_TENSOR_PUBLISH_RMS")) &&
             kernels::small_raw(mlp.route);
    const bool push=enabled("P60_TENSOR_PUBLISH_RMS") && relay::ReturnShape::normalized(h) && warp_rank;
    const moe::Router selector=moe::Router::compile(mlp,plan.cut.front().device.cc,n,warp_rank,push && n>1);
    const bool quads=enabled("P60_TENSOR_RETURN_QUADS") && relay::ReturnShape::accepts(h,n);
    const bool post_attention=enabled("P60_TENSOR_POST_ATTENTION");
    float *mapped_input=nullptr;
    const size_t data_bytes,front_bytes,route_bytes;
    std::vector<std::unique_ptr<Card>> cards;
    Storage inbox,reply,votes,result;
    GraphProgram tape;
    StageTrace prompt_trace{1};
    Selection &select;
    std::vector<int> pages,vote_slots,receipts;
    int header=-1;
    std::vector<int> readers;
    size_t tail=0;
    placement::Fanout fronts,expert_work,word_work;
    placement::ArrivalOrder read_front,read_expert,read_word;
    void plan_branches(){
        fronts.fork("front",attn,[&](int j){return plan.cut[j].front_time;});
        expert_work.fork("moe",n,[&](int j){return plan.cut[j].compute+plan.cut[j].relay;});
        word_work.bind("head",n,1,[&](int j){
            auto &shard=plan.cut[j];
            return 2.*h*shard.word.size/shard.device.bytes_us+shard.relay;
        });
        const double spacing=plan.cut.front().device.launch_us;
        read_front.bind(attn,spacing,[&](int i){return plan.cut[fronts.order[i]].front_time;});
        read_expert.bind(n,spacing,[&](int i){
            auto &shard=plan.cut[expert_work.order[i]];
            return shard.compute+shard.relay;
        });
        read_word.bind(n,spacing,[&](int i){
            auto &shard=plan.cut[word_work.order[i]];
            return 2.*h*shard.word.size/shard.device.bytes_us+shard.relay;
        });
    }
    Decoder(const Shape &spec,Assignment map,int front,bool sliced,Selection &choice):
        s(spec),plan(std::move(map)),n(int(plan.cut.size())),attn(front),channels(sliced),
        h(s.H),data_bytes(4ull*h),front_bytes(data_bytes+4),route_bytes(data_bytes+sizeof(Rank)*s.K),
        select(choice){}
    void load(const Catalog &source,const language::Request &request){
        inbox.reserve(-1,route_bytes,true);reply.reserve(-1,data_bytes*std::max(1,n-1),true);
        votes.reserve(-1,n*sizeof(language::Best),true);result.reserve(-1,sizeof(int),true);
        header=tape.bind(inbox,"staged.input",Dynamic::Ranks);
        if(push){
            check(cudaSetDevice(plan.cut[0].device.id));
            check(cudaHostGetDevicePointer(&mapped_input,inbox.p,0));
        }
        for(int j=0;j<n;++j){
            if(j)pages.push_back(tape.plan.buffer(-1,data_bytes,reply.get<float>()+size_t(j-1)*h,
                                     Dynamic::Token,"staged.return."+std::to_string(j),true));
            vote_slots.push_back(tape.plan.buffer(-1,sizeof(language::Best),votes.get<language::Best>()+j,
                                     Dynamic::Logits,"staged.best."+std::to_string(j),true));
            cards.emplace_back(std::make_unique<Card>(plan.cut[j],j,s));
        }
        std::vector<std::future<void>> loading;
        for(int j=0;j<n;++j)loading.emplace_back(std::async(std::launch::async,[&,j](){
            auto &c=*cards[j];
            c.init(s,request,plan,reply,votes,inbox);c.upload(s,source,channels);
        }));
        for(auto &task:loading)task.get();
        for(int j=1;j<n;++j){
            auto &c=*cards[j];
            receipts.push_back(tape.plan.map_cpu(c.id,pages[j-1],c.receipt));
            if(mapped)readers.push_back(tape.plan.map_cpu(c.id,header,const_cast<unsigned*>(c.input_page)));
        }
        for(auto &p:cards){
            auto &c=*p;
            std::cout<<"RESIDENT "<<c.id<<" parameters="<<c.weights<<" kv="<<c.cache<<" scratch="<<c.scratch
                <<" gate_width="<<c.width<<" experts="<<c.part.expert.size<<" groups="<<c.groups
                <<" words="<<c.vocab<<" expanded="<<c.expanded<<" bf16_rounded="<<c.counters[1]<<std::endl;
        }
    }
    Card &active()const{return *cards[ordinal];}
    int ordinal=0,layer=-1;
    int tensor(Storage &x,const std::string &what,Dynamic dyn=Dynamic::None){
        return tape.bind(x,"L"+std::to_string(layer)+"."+what,dyn);
    }
    int packet(){return tensor(active().packet,"packet",Dynamic::Ranks);}
    int hidden(){return tensor(cards[0]->residual,"hidden",Dynamic::Token);}
    int position(){return tensor(cards[0]->cursor,"position",Dynamic::CachePosition);}
    int winner(){return tensor(cards[0]->winner,"winner",Dynamic::Token);}
    Group* start(int j,const std::vector<Group*> &waits={}){
        ordinal=j;return tape.start(cards[j]->id,waits);
    }
    Key key(Op op,int cols,int rows=1){
        return shape_key(op,active().id,active().cc,cols,rows,s.E,s.K,n);
    }
    void simple(Op op,Kernel kernel,int threads,std::vector<int> in,std::vector<int> out,Dispatch run,
                int cols=0,int rows=1){
        tape.op(key(op,cols?cols:h,rows),{kernel,threads,0},std::move(in),std::move(out),std::move(run));
    }
    void copy(int from,int to,void *dst,const void *src,size_t bytes,cudaMemcpyKind type){
        simple(type==cudaMemcpyDeviceToHost?Op::TransferOut:Op::TransferIn,Kernel::HostBridge,0,{from},{to},
            [=](cudaStream_t st){check(cudaMemcpyAsync(dst,src,bytes,type,st));},int(bytes));
    }
    void send(size_t bytes){
        copy(packet(),header,inbox.p,active().packet.p,bytes,cudaMemcpyDeviceToHost);
    }
    void receive(size_t bytes){
        if(!mapped){copy(header,packet(),active().packet.p,inbox.p,bytes,cudaMemcpyHostToDevice);return;}
        const auto &c=active();
        require(c.index && bytes<=c.packet.bytes && bytes<=inbox.bytes && bytes<=INT_MAX,"mapped input range");
        auto job=relay::HostInput::bind(key(Op::TransferIn,int(bytes)),c.input_page,c.packet.p);
        tape.op(job.shape,job.code,{readers.at(c.index-1)},{packet()},[=](cudaStream_t st){job.issue(st);});
    }
    int contribution(){return tensor(active().sum,"shard_output",Dynamic::Token);}
    void deliver(){
        if(ordinal)copy(contribution(),pages.at(ordinal-1),reply.get<float>()+(ordinal-1)*h,
                        active().sum.p,data_bytes,cudaMemcpyDeviceToHost);
    }
    void residual(int count,Storage *bias){
        auto &c=active();
        auto *x=c.residual.get<float>(),*y=c.sum.get<float>(),*mapped=c.returns;
        const float *z=bias?bias->get<float>():nullptr;
        std::vector<int> in={hidden(),contribution()};
        if(bias)in.push_back(tensor(*bias,"out_bias"));
        in.insert(in.end(),pages.begin(),pages.begin()+count-1);
        simple(Op::Residual,Kernel::HostBridge,quads?64:256,in,{hidden()},[=](cudaStream_t st){
            if(quads)relay::receive<true>(x,y,mapped,z,h,h,1,count,st);
            else add_shards<<<(h+255)/256,256,0,st>>>(x,y,mapped,z,h,count);
        });
    }
    void normalize(Storage &gamma,bool include_position){
        auto &c=active();auto *x=c.residual.get<float>(),*g=gamma.get<float>(),*dst=c.packet.get<float>();
        int *pos=include_position?c.packet.get<int>(data_bytes):nullptr;
        auto *cursor=c.cursor.get<int>();
        std::vector<int> in={hidden(),tensor(gamma,"rms")};
        if(include_position)in.push_back(position());
        float *page=push && (include_position?attn>1:n>1)?mapped_input:nullptr;
        std::vector<int> out={packet()};
        if(page)out.push_back(header);
        simple(Op::Norm,page?Kernel::HostBridge:Kernel::Unary,256,in,out,[=](cudaStream_t st){
            if(push)relay::ReturnShape::columns(h,[&](auto width){
                kernels::publish_rms<decltype(width)::value><<<1,256,0,st>>>(x,g,dst,s.epsilon,pos,cursor,page);
            });
            else rms<<<1,256,0,st>>>(x,g,dst,h,s.epsilon,pos,cursor);
        });
    }
    const bool fold_rms=enabled("P60_TENSOR_FOLD_RMS");
    std::vector<int> mapped_returns;
    int published=-1;
    void add_norm(int count,Storage *bias,Storage &gamma,bool with_position){
        auto &c=active();
        auto spec=key(Op::ResidualNorm,h);
        spec.shards=count;spec.layout=Layout::MappedPacket;
        const bool post=push && (with_position?attn>1:n>1);
        spec.semantics=unsigned(with_position)+2*unsigned(bias!=nullptr)+4*unsigned(post);
        const auto pair=norms::Pair::compile(select.db,spec,fold_rms);
        if(!pair){
            residual(count,bias);normalize(gamma,with_position);
            return;
        }
        if(mapped_returns.empty())for(int j=1;j<n;++j)
            mapped_returns.push_back(tape.plan.map_cpu(c.id,pages[j-1],c.returns+size_t(j-1)*h));
        std::vector<int> in={contribution(),hidden(),tensor(gamma,"rms")},out={hidden(),packet()};
        in.insert(in.end(),mapped_returns.begin(),mapped_returns.begin()+count-1);
        auto *x=c.residual.get<float>();
        norms::Operands a{x,c.packet.get<float>(),c.sum.get<float>(),x,gamma.get<float>()};
        a.epsilon=s.epsilon;a.participants=count;a.replies=c.returns;
        if(bias){
            a.bias=bias->get<float>();
            in.push_back(tensor(*bias,"out_bias"));
        }
        if(with_position){
            a.index=c.packet.get<int>(data_bytes);
            a.cursor=c.cursor.get<int>();
            in.push_back(position());
        }
        if(post){
            if(published<0)published=tape.plan.map_cpu(c.id,header,mapped_input);
            a.published=mapped_input;
            out.push_back(published);
        }
        tape.op(pair.shape,pair.code,std::move(in),std::move(out),
            [=](cudaStream_t st){norms::launch(pair.shape,pair.code,a,st);});
    }
    void project(Op op,Storage &weight,Storage *bias,Storage &input,Storage &out,
                 int cols,int rows,const std::string &role){
        auto &c=active();
        dense::Bindings views{tensor(weight,role),tensor(input,"vector",Dynamic::Token),
                              tensor(out,role+".out",Dynamic::Logits),bias?tensor(*bias,role+".bias"):-1};
        auto k=shape_key(op,c.id,c.cc,cols,rows,0,0,n);
        k.sum=Sum::VectorF32;
        auto mat=dense::Linear::bind(tape.plan,k,views);
        auto choice=select.pick(mat.key,tape,[=](Choice x,cudaStream_t st){mat.issue(x,st);});
        tape.op(mat.key,choice,views.reads(),{views.output},[=](cudaStream_t st){mat.issue(choice,st);});
    }
    void attention_branch(){
        auto &c=active();auto &w=c.layers[layer];
        if(ordinal)receive(front_bytes);
        project(Op::Gemv,w.qkv,&w.qkv_bias,c.packet,c.projection,h,c.rows,"qkv");
        int heads=c.q/s.D,groups=c.groups,cap=w.kv.layout.slots();
        const auto window=c.part.history.bind(token.at(layer).partition(groups));
        auto rotation=attention::Rotation{s.theta,s.factor,s.initial,s.fast,s.slow};
        auto gain=rotation.magnitude();
        attention::Context ctx{c.projection.get<float>(),c.attention_out.get<float>(),
            c.attention_parts.get<float>(),w.kv.keys.get<half>(),w.kv.values.get<half>(),
            c.packet.get<int>(data_bytes),c.freq.get<float>(),w.sink.get<float>()};
        const int qkv=tensor(c.projection,"query");
        attention::Operands args{packet(),qkv,qkv,qkv,tensor(c.attention_out,"attention",Dynamic::Token),
            tensor(c.attention_parts,"online_parts"),tensor(c.freq,"yarn"),tensor(w.sink,"sinks")};
        attention::lower(tape.plan,select.db,c.cc,window,w.kv,args,[&](attention::Step node){
            auto code=node.code;
            tape.op(node.key,code,std::move(node.in),std::move(node.out),[=](cudaStream_t st){
                if(code.impl==Kernel::RotaryKV){
                    attention::rotate_store<<<(heads+groups+3)/4,code.threads,0,st>>>(ctx,heads,groups,cap,gain,window.cohort!=0);
                }else if(code.impl==Kernel::SinkGqa || code.impl==Kernel::SinkDifference || code.impl==Kernel::SinkTile || code.impl==Kernel::SinkSubgroup)
                    attention::run(window,code.impl,ctx,st);
                else throw std::logic_error("unbound history operation");
            });
        });
        if(post_attention && ordinal){
            auto key=matrix_key(Op::Gemv,c.id,c.cc,c.q,h,0,0,n);
            key.semantics=32;
            Projection out{w.output.get<half>(),c.attention_out.get<float>(),nullptr,c.receipt,c.q,h};
            auto option=select.pick(key,tape,[=](Choice x,cudaStream_t st){send_projection(out,x,st);});
            tape.op(key,option,
                {tensor(w.output,"attention_output"),tensor(c.attention_out,"attention")},
                {receipts[ordinal-1]},[=](cudaStream_t st){send_projection(out,option,st);});
        }else{
            project(Op::Gemv,w.output,nullptr,c.attention_out,c.sum,c.q,h,"attention_output");
            deliver();
        }
    }
    void route_input(){
        auto &c=active();auto &w=c.layers[layer];
        add_norm(attn,&w.output_bias,w.post,false);
        project(Op::Logits,w.router,&w.router_bias,c.packet,c.scores,h,s.E,"router");
        auto *score=c.scores.get<float>();auto *map=c.slots.get<Slot>();auto *r=c.packet.get<Rank>(data_bytes);
        std::vector<int> outputs={packet()};
        Rank *page=nullptr;
        if(push && n>1){
            page=reinterpret_cast<Rank*>(mapped_input+h);
            outputs.push_back(header);
        }
        tape.op(selector.key,selector.code,{tensor(c.scores,"scores"),tensor(c.slots,"slots"),packet()},
            outputs,[=](cudaStream_t st){selector.issue(score,map,r,st,page);});
        if(n>1 && !push)send(route_bytes);
    }
    void expert_branch(){
        auto &c=active();auto &w=c.layers[layer];
        if(ordinal)receive(route_bytes);
        const bool relay=direct && ordinal;
        const bool join_down=c.part.down.fused;
        auto &lane=tape.parts.back()->lane;
        const int request=packet();
        moe::Slice slice{c.id,c.cc,n,c.width,channels?moe::Result::ChannelSum:moe::Result::ExpertSum,
                         paired,join_down,relay};
        moe::Operands views{
            tensor(w.gate,"experts.gate_up"),tensor(w.down,"experts.down"),request,request,
            tensor(c.activations,"gate.up",Dynamic::Token),join_down?-1:tensor(c.partial,"selected",Dynamic::Token),
            tensor(w.gate_bias,"gate_bias"),w.down_bias.p?tensor(w.down_bias,"down_bias"):-1,
            relay?receipts[ordinal-1]:contribution()
        };
        int hit=channels?1:-1;
        moe::lower(mlp,slice,views,[&](moe::Step step){
            const auto &k=step.key;
            const auto command=moe::BoundExpert::bind(tape.plan,mlp,k,c.id,ordinal,step.in,{step.out},
                                                      c.part.expert,data_bytes);
            auto run=[command](Choice code,cudaStream_t st){command.run(code,st);};
            if(k.op==Op::Reduce){
                const Choice code{relay?Kernel::HostBridge:Kernel::Ordered,256,0};
                tape.op(k,code,std::move(step.in),{step.out},[=](cudaStream_t st){run(code,st);});
                return;
            }
            // Inspect only a previously unmeasured whole bank. One set
            // of selected ranks governs both projections in this layer.
            if(hit<0 && select.requested(k) && !select.db.measured(k)){
                tape.materialize_inputs();
                std::vector<Rank> ids(s.K);
                check(cudaStreamSynchronize(lane.stream));
                check(cudaMemcpy(ids.data(),command.shifted.rank,sizeof(Rank)*ids.size(),cudaMemcpyDeviceToHost));
                hit=0;
                for(const auto &a:ids)hit|=unsigned(a.id-command.shifted.first)<unsigned(command.shifted.count);
            }
            auto choice=hit==0 && !select.db.measured(k)?select.db.bind(k):select.pick(k,tape,run);
            tape.op(k,choice,std::move(step.in),{step.out},[=](cudaStream_t st){run(choice,st);});
        });
        if(!relay)deliver();
    }
    void vocabulary(Key k,Choice code,std::vector<int> inputs,int output,int first){
        tape.op(k,code,inputs,{output},[this,k,code,inputs,output,first](cudaStream_t st){
            language::Readout::issue(tape.plan,k,code,inputs,output,first,st);
        });
    }
    void head(){
        auto &main=*cards.front();
        auto *sender=start(0);
        normalize(main.norm,false);if(n>1 && !push)send(data_bytes);
        std::vector<Group*> pending;
        for(int j:word_work.order){
            pending.push_back(start(j,{sender}));
            auto &c=active();
            if(j)receive(data_bytes);
            auto k=shape_key(Op::Head,c.id,c.cc,h,c.vocab,0,0,n);
            k.sum=Sum::VectorF32;
            using Readout=language::Readout;
            Readout::Buffers view{tensor(c.words,"vocabulary"),packet(),
                Readout::compact()?-1:tensor(c.logits,"vocabulary.out",Dynamic::Logits),
                tensor(c.tiles,"vote_tiles"),tape.plan.map_cpu(c.id,vote_slots[j],c.votes+j)};
            Readout::lower(tape.plan,select.db,k,view,true,
                [&](const dense::Linear &mat){
                    return select.pick(mat.key,tape,
                                       [=](Choice x,cudaStream_t st){mat.issue(x,st);});
                },
                [&](Key op,Choice choice,std::vector<int> in,int out){
                    vocabulary(op,choice,std::move(in),out,c.part.word.start);
                });
        }
        read_word.gather(pending);
        start(0,pending);
        std::vector<int> inputs;
        for(int j=0;j<n;++j)inputs.push_back(tape.plan.map_cpu(main.id,vote_slots[j],main.votes+j));
        inputs.push_back(tensor(main.offsets,"word_cuts"));
        auto join=language::Readout::join(main.cc,main.id,n);
        vocabulary(join,select.db.bind(join),std::move(inputs),winner(),0);
        auto *out=main.winner.get<int>();
        copy(winner(),tensor(result,"output",Dynamic::Token),result.p,out,4,cudaMemcpyDeviceToHost);
    }
    bool bind(const language::Request &req,bool graphs,bool chain,bool scalar_input){
        auto &main=*cards.front();
        plan_layers();
        plan_branches();
        // An enabled tuner with a complete, legal registry does no work.
        // The cursor remains at zero until a real missing kernel needs input.
        tape.prime=false;
        auto *embedding=main.tables.get<half>();auto *tokens=main.prompt.get<int>();
        auto *cur=main.cursor.get<int>(),*win=main.winner.get<int>();auto *x=main.residual.get<float>();
        int prompt=int(req.prompt.size());
        std::vector<Group*> previous;
        for(const auto &block:token.blocks){
            layer=block.index;
            auto *sender=start(0,previous);
            const bool terminal=layer+1==int(token.blocks.size()) && scalar_input &&
                    !input.blocks.back().feed && !input.blocks.back().mix && input.blocks.back().history;
            if(terminal){
                tape.state.first=tape.parts.size()-size_t(attn==1);
                tape.state.enabled=true;
            }
            if(!layer){
                simple(Op::TokenEmbedding,Kernel::TokenCursor,256,
                  {tensor(main.tables,"embedding"),tensor(main.prompt,"prompt"),position(),winner()},{hidden()},
                  [=](cudaStream_t st){
                    language::cursor_lookup<<<(h+255)/256,256,0,st>>>(embedding,tokens,prompt,cur,win,x,h);
                  });
                normalize(main.layers[layer].pre,true);
            }else add_norm(n,nullptr,main.layers[layer].pre,true);
            if(attn>1 && !push)send(front_bytes);
            previous.clear();
            for(int j:fronts.order){
                if(attn>1)previous.push_back(start(j,{sender}));
                attention_branch();
            }
            if(terminal)tape.state.stop=tape.parts.size();
            if(attn>1){read_front.gather(previous);sender=start(0,previous);}
            route_input();
            previous.clear();
            for(int j:expert_work.order){
                previous.push_back(start(j,{sender}));
                expert_branch();
            }
            read_expert.gather(previous);
        }
        start(0,previous);residual(n,nullptr);
        simple(Op::History,Kernel::Elementwise,1,{position()},{position()},
            [=](cudaStream_t st){advance<<<1,1,0,st>>>(cur);});
        tape.state.advance=int(tape.plan.ops.size())-1;
        tail=tape.parts.size();
        head();
        const bool advanced=tape.prime;
        if(advanced)sync();
        tape.prime=false;
        tape.capture(graphs,chain,tail,token,input);
        return advanced;
    }
    void sync(){
        auto &g=*tape.parts.back();
        g.lane.select();check(cudaStreamSynchronize(g.lane.stream));
    }
    int next(int step){
        if(tape.profile && !(step%32)){tape.sample(step);sync();tape.trace.collect(tape.parts.back()->lane);}
        else {tape.prefix(tail);tape.vote(tail);sync();}
        int id=*result.get<int>();
        require(id>=0 && id<s.vocab,"invalid distributed greedy result");
        return id;
    }
};
}} // p60::tensor

