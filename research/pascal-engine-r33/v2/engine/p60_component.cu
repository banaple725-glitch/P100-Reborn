#include <iomanip>
#include "p60_tuning.cuh"
#include "p60_expert_tuning.cuh"
#include "p60_relay_calibration.cuh"
#include "p60_word_plan.cuh"
#include "p60_checkpoint.cuh"
#include "p60_span_price.cuh"
#include <iostream>
#include <chrono>
#include <set>
using namespace p60;
int main(int argc,char **argv){
    try{
        require(argc>=6,"usage: component weights.gguf layer.map plan.txt device_count {embedding_rows...|--input-f32 input output}");
        const int n=std::stoi(argv[4]);
        int total=0;check(cudaGetDeviceCount(&total));require(n>0 && n<=total,"device range");
        std::vector<Device> cards;
        // The bandwidth and launch numbers are planner cost estimates in bytes/us and us.
        std::vector<int> ids;
        const bool choose=std::getenv("P60_AUTO_CARDS")!=nullptr;
        const char *maximum=std::getenv("P60_CARD_MAX");
        require(!maximum || (choose && !std::getenv("P60_ORDINALS")),"card limits require automatic placement");
        if(const char *v=std::getenv("P60_ORDINALS")){
            std::istringstream input(v);
            std::string word;
            while(std::getline(input,word,',')){
                size_t length=0;
                int d=std::stoi(word,&length);
                require(word.size()==length && d>=0 && d<total &&
                        std::find(ids.begin(),ids.end(),d)==ids.end(),"device selection");
                ids.push_back(d);
            }
            require(int(ids.size())==n,"device count differs from selection");
        }else for(int d=0;d<(choose?total:n);d++)ids.push_back(d);
        FileBank source(argv[1],argv[2]);
        const auto m=source.spec();
        const char *text_descriptor=std::getenv("P60_TEXT_GQA");
        const auto text_shape=text_descriptor?TextAttention::parse(text_descriptor):TextAttention{};
        const char *recurrent_descriptor=std::getenv("P60_TEXT_GDN");
        require(!text_descriptor || !recurrent_descriptor,"two different decoder bindings");
        const auto gdn_shape=recurrent_descriptor?TextRecurrent::parse(recurrent_descriptor):TextRecurrent{};
        TextSpan text_blocks(argv[1],argv[2],source,text_descriptor?text_shape.capacity:gdn_shape.capacity);
        const bool decode=std::string(argv[5])=="--greedy";
        language::Request request;
        if(decode){
            require(argc==8 && source.index()==0 && (text_descriptor || recurrent_descriptor),"invalid greedy text arguments");
            request.read(argv[6]);
        }
        const size_t copies=1+text_blocks.stages.size();
        auto *banks=text_blocks.routed_sample;
        const auto &geometry=banks?banks->spec():m;
        const bool fixed_only=banks==nullptr;
        if(fixed_only)require(n==1,"dense feed needs a single owner");
        const auto history_bytes=(decode?request.primary_bytes(m.hidden):0)+text_blocks.extra+(text_descriptor?text_shape.resident_bytes(m.hidden):
            recurrent_descriptor?gdn_shape.resident_bytes(m.hidden):0);
        require(history_bytes<=UINT64_MAX-text_blocks.fixed_bytes,"state and FFN extent");
        const uint64_t state_bytes=history_bytes+text_blocks.fixed_bytes;
        // The dense matrices are charged once to the state budget. Split
        // only the remaining bank space. With sharded projections each
        // front can allocate extra worker scratch, including fixed layers.
        const size_t slots=std::getenv("P60_FRONT_CARDS")?copies:std::max<size_t>(1,text_blocks.routed_count);
        const bool ranked=std::getenv("P60_RANKED_COPY")!=nullptr;
        const bool direct=std::getenv("P60_RANKED_VIEW")!=nullptr;
        const auto policy=direct?ReturnPolicy::RankedView:ranked?ReturnPolicy::RankedCopy:ReturnPolicy::Individual;
        for(int d:ids){
            if(choose){
                cudaDeviceProp p;check(cudaGetDeviceProperties(&p,d));
                const int cc=10*p.major+p.minor;
                if(!pascal_cc(cc) || ((geometry.packed_routed || geometry.native_branches) && cc!=60))continue;
            }
            cards.push_back(query({d,768ull<<20,decode && !maximum?request.shard_bytes(m.hidden,n):0,0,10000.,2.}));
        }
        // Keep the full attention block, F16 KV, and scratch on the owner.
        if(!choose){
            require(state_bytes<=cards.front().remaining(),"decoder history and fixed FFN do not fit");
            cards.front().state+=state_bytes;
            placement::per_layer_capacity(cards,slots);
        }
        placement::Decision picked;
        std::unique_ptr<text::SpanPrice> front_search;
        double planning_ms=0;
        const auto placement_begin=std::chrono::steady_clock::now();
        std::vector<placement::Budget> prices;
        if(choose && fixed_only){
            // No fabricated expert team. Keep the complete dense stack on
            // an eligible device, preferring the most remaining capacity.
            const auto vocab=decode && maximum?request.shard_bytes(m.hidden,1):0;
            for(auto d:cards){
                if(d.remaining()<state_bytes || d.remaining()-state_bytes<vocab)continue;
                d.state+=state_bytes+vocab;
                ++picked.considered;
                if(picked.chosen.empty() || picked.chosen.front().remaining()<d.remaining())picked.chosen={d};
            }
            require(!picked.chosen.empty(),"no device fits the dense stack");
            cards=picked.chosen;
            picked.worst=double(text_blocks.fixed_bytes)/cards.front().bytes_us;
            prices.push_back({1,picked.considered,0,placement::head_cost(m,cards,decode?request.vocab:0)});
        }else if(choose){
            auto links=placement::relay_paths(cards,geometry);
            if(maximum){
                std::function<void(placement::Decision&)> projection;
                if(std::getenv("P60_JOINT_FRONT")){
                    require(decode && std::getenv("P60_PRICE_FRONT") && std::getenv("P60_FRONT_CARDS") &&
                            std::getenv("P60_STACK_PROJECTIONS"),"missing stacked projection policy");
                    front_search=std::make_unique<text::SpanPrice>(geometry,policy,text_blocks,recurrent_descriptor!=nullptr,gdn_shape,text_shape);
                    projection=std::ref(*front_search);
                }
                auto range=placement::choose_count(geometry,cards,n,std::stoi(maximum),policy,links,state_bytes,slots,
                                decode?request.vocab:0,[&](int count)->uint64_t{
                                    return decode?request.shard_bytes(m.hidden,count):0;
                                }, {},projection,std::getenv("P60_SEARCH_FRONT")!=nullptr);
                prices=std::move(range.costs);
                picked=std::move(range.plan);
            }else picked=placement::choose(geometry,cards,n,policy,links,state_bytes,slots);
            planning_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-placement_begin).count();
            cards=picked.chosen;
            std::cout<<"topology_solver candidates="<<picked.considered<<" predicted_us="<<picked.worst<<" selected=";
            for(auto &d:cards)std::cout<<d.id<<',';
            std::cout<<"\n";
        }
        const int owner=cards.front().id;
        const bool external=std::string(argv[5])=="--input-f32";
        size_t rows=decode?request.positions():argc-5;
        std::ifstream frames;
        std::ofstream result;
        std::vector<float> x(m.hidden);
        if(external){
            require(argc==8,"missing input or output path");
            frames.open(argv[6],std::ios::binary|std::ios::ate);
            const auto bytes=frames.tellg();
            require(bool(frames) && bytes>0 && uint64_t(bytes)%m.page()==0,"wrong activation width");
            frames.seekg(0);rows=size_t(bytes)/m.page();
            result.open(argv[7],std::ios::binary);
            require(bool(result),"output stream");
        }
        if(text_descriptor)require(rows<=size_t(text_shape.capacity),"text sequence exceeds KV allocation");
        if(recurrent_descriptor)require(rows<=size_t(gdn_shape.capacity),"GDN sequence exceeds configured context");
        auto load=[&](size_t a){
            if(external){
                require(bool(frames.read(reinterpret_cast<char*>(x.data()),m.page())),"short activation");
            }else{
                const auto row=std::stoul(argv[a+5]);require(row<=UINT_MAX,"input row");
                x=source.embedding(unsigned(row));
            }
            for(auto v:x)require(std::isfinite(v),"non-finite input");
        };
        if(decode)x=source.embedding(request.prompt.front());else load(0);
        // One row transport for dense, routed and decoder components. A
        // complete text request still uses the shared generation lifecycle.
        auto run_rows=[&](cudaStream_t st,float *input,auto issue,auto finish,auto report){
            std::vector<float> y(m.hidden);
            for(size_t a=0;a<rows;++a){
                if(a)load(a);
                check(cudaMemcpyAsync(input,x.data(),m.page(),cudaMemcpyHostToDevice,st));
                auto *output=issue(a);
                check(cudaMemcpyAsync(y.data(),output,m.page(),cudaMemcpyDeviceToHost,st));
                finish();
                double sq=0;
                for(auto v:y){require(std::isfinite(v),"nonfinite output");sq+=double(v)*v;}
                report(a,sq);
                if(external)require(bool(result.write(reinterpret_cast<const char*>(y.data()),m.page())),"output write");
            }
            if(external){
                result.close();require(bool(result),"final activation output");
                std::cout<<"hidden_rows="<<rows<<" bytes_per_row="<<m.page()<<" output=fp32\n";
            }
        };
        std::unique_ptr<RouterBinary> binary;
        std::string binary_id;
        if(const char *dir=std::getenv("P60_CUBIN_DIR")){
            const char *sha=std::getenv("P60_CUBIN_SHA256");
            require(sha && std::strlen(sha)==64,"cubin binding requires a build digest");
            require(banks && geometry.key(Op::Logits,m.hidden,geometry.route.experts).binary_router(),"cubin router is incompatible with this model");
            binary_id=sha;
            binary=std::make_unique<RouterBinary>(owner,dir);
        }
        Registry db;
        const char *tuning=std::getenv("P60_REGISTRY");
        if(tuning){
            if(!banks){
                db=Registry(domain(m,fixed_layout(source.feed()),cards,owner)+".fixed"+std::to_string(int(source.feed().kind)));
                db.load(tuning);
            }
            else db=router_registry(tuning,*banks,cards,owner,policy,0,std::getenv("P60_TUNE_ROUTER")!=nullptr,&x,binary.get(),binary_id);
        }
        if(const auto *history=std::getenv("P60_PANEL_TIMES"))db.panel_history(history);
        ExpertExecutor op(m,owner,cards,source.view(),db,true,policy,binary.get(),
                          copies>1?&text_blocks.streams:nullptr);
        std::unique_ptr<DecoderBlock> decoder;
        if(recurrent_descriptor){
            auto projection=source.read_tensor<half>("attention_output",Scalar::F16,size_t(gdn_shape.width())*m.hidden);
            auto gamma=source.read_tensor<float>("norm_after",Scalar::F32,m.hidden);
            BlockWeights w{projection.data(),gamma.data(),gdn_shape.eps};
            decoder=std::make_unique<DecoderBlock>(op,gdn_shape.mixer(),w,db,true,&source,nullptr,&gdn_shape);
            std::cout<<"text_gdn layer="<<source.index()<<" k_heads="<<gdn_shape.keys<<" v_heads="<<gdn_shape.heads<<" dim=128 taps=4"
                     <<" context="<<gdn_shape.capacity<<" history_state_bytes="<<gdn_shape.state_bytes()<<"\n";
        }
        if(text_descriptor){
            const size_t count=size_t(text_shape.dim)*text_shape.heads*m.hidden;
            auto projection=source.read_tensor<half>("attention_output",Scalar::F16,count);
            auto gamma=source.read_tensor<float>("norm_after",Scalar::F32,m.hidden);
            BlockWeights w{projection.data(),gamma.data(),text_shape.eps};
            decoder=std::make_unique<DecoderBlock>(op,text_shape.mixer(),w,db,true,&source,&text_shape,nullptr,nullptr,rows);
            std::cout<<"text_gqa layer="<<source.index()<<" head_count="<<text_shape.heads
                     <<" kv_heads="<<text_shape.kv_heads<<" dim="<<text_shape.dim<<" rope="<<text_shape.rotary
                     <<" context="<<text_shape.capacity<<" cache_bytes="<<text_shape.mixer().history().bytes()<<"\n";
        }
        if(decoder)text_blocks.bind(*decoder,owner,cards,db,policy,binary.get(),rows);
        const bool tune_experts=std::getenv("P60_TUNE_EXPERTS")!=nullptr;
        require(!tune_experts || (tuning && banks),"expert tuning needs routed banks and a registry");
        std::ofstream plan(argv[3]);plan<<"owner "<<owner<<"\n";
        auto attend=[&](int layer,const TextAttention &g,const DecoderBlock &block){
            if(block.score_grid())plan<<"causal_grid layer="<<layer<<" capacity="<<g.capacity
                                      <<" request_positions="<<rows<<" blocks_per_head="<<block.score_grid()
                                      <<" heads="<<g.heads<<"\n";
        };
        if(decoder){
            attend(source.index(),text_shape,*decoder);
            for(const auto &t:text_blocks.stages)attend(t->index,t->gqa,*t->block);
        }
        for(const auto &c:cards)plan<<"device "<<c.id<<" cc="<<c.cc<<" root="<<c.root<<" numa="<<c.numa
             <<" total="<<c.total<<" free="<<c.free<<" reserve="<<c.reserved<<" state="<<c.state<<"\n";
        if(choose){
            plan<<"topology candidates="<<picked.considered<<" predicted_us="<<picked.worst<<"\n";
            if(front_search)plan<<"front_search duration_ms="<<planning_ms
                <<" lookups="<<front_search->cache.lookups<<" hits="<<front_search->cache.hits
                <<" cached_shapes="<<front_search->cache.single.size()<<"\n";
            front_search.reset();
            for(const auto &item:prices){
                plan<<"bank_budget count="<<item.count<<" candidates="<<item.placements;
                if(item.placements)plan<<" moe_us="<<item.expert_us<<" vocab_us="<<item.head_us;
                if(item.front_us>0)plan<<" front_us="<<item.front_us<<" samples="<<item.front_samples
                                  <<" front_slices="<<item.front_slices;
                if(item.front_evaluated)plan<<" front_evaluated="<<item.front_evaluated;
                plan<<" selected="<<(size_t(item.count)==cards.size())<<"\n";
            }
            for(const auto &d:cards)if(d.host_reference)
                plan<<"cpu_link "<<owner<<" "<<d.id<<" bytes="<<d.host_reference<<" median_us="<<d.host_median<<" p90_us="<<d.host_p90<<"\n";
        }
        if(text_blocks.fixed_bytes)plan<<"feed_budget fixed_bytes="<<text_blocks.fixed_bytes
            <<" routed_layers="<<text_blocks.routed_count<<" fixed_layers="<<copies-text_blocks.routed_count
            <<" slots="<<slots<<"\n";
        plan<<"relay_model "<<(op.placement().ranked?"shared_ranks":"individual")
            <<" mapped="<<op.placement().direct<<" packet_bytes="<<op.placement().packet
            <<" reply_bytes="<<op.placement().reply<<" pinned_bytes="<<op.placement().memory.pinned<<"\n";
        for(auto &t:op.placement().placement.banks)
            plan<<"bank "<<t.device<<" first="<<t.begin<<" count="<<t.count<<" bytes="<<t.bytes
                <<" estimated_us="<<t.estimated_us<<"\n";
        for(const auto &g:op.grouped_views()){
            const auto matrices=g.at(g.expert_at(0));
            plan<<"group "<<g.device<<" experts="<<g.count<<" stride="<<g.expert_stride
                <<" gate_ld="<<matrices.gate.ld<<" up_ld="<<matrices.up.ld<<" down_ld="<<matrices.down.ld<<"\n";
        }
        require(bool(plan),"output plan");
        std::cout<<"loaded component layer="<<source.index()<<" H="<<m.hidden<<" I="<<m.intermediate
          <<" E="<<m.route.experts<<" K="<<m.route.k<<" shared="<<m.shared_width
          <<" gate_bits="<<m.item(m.shared_gate)*8<<" router_bits="<<m.item(m.router)*8
          <<" banks="<<op.placement().placement.banks.size()<<" routed="<<(m.packed_routed?"PackedRouted":"WarpF32")<<" router_and_shared="<<(m.native_branches?"NativeStep":"WarpF32")
          <<" mapped_read="<<op.placement().direct<<" ranked="<<op.placement().ranked<<" pinned="<<op.placement().memory.pinned<<"\n";
        check(cudaSetDevice(owner));
        std::vector<Rank> ranks(m.route.k);
        std::vector<int> previous;
        const bool tune_front=std::getenv("P60_TUNE_FRONT");
        require(!tune_front || (decoder && tuning),"projection tuning needs a decoder and registry");
        auto projections=[&]{
            // Synchronizing the owner after finish covers the other layers
            // and their explicit pinned host exchanges as well.
            op.synchronize();
            int added=0,changed=0;
            auto select=[&](const Key &k,int device,const half *weights,const float *activation){
                if(!db.measured(k)){
                    std::vector<float> values(k.columns);
                    check(cudaMemcpy(values.data(),activation,4ull*k.columns,cudaMemcpyDeviceToHost));
                    measure_projection(db,k,device,weights,values,nullptr,true);
                    auto c=db.bind(k);
                    std::cout<<"projection_binding width="<<k.columns<<" rows="<<k.rows
                             <<" cc="<<k.cc<<" impl="<<int(c.impl)<<" threads="<<c.threads<<"\n";
                    ++added;
                }
                return db.bind(k);
            };
            changed+=decoder->select_front(select);
            for(auto &item:text_blocks.stages)changed+=item->block->select_front(select);
            if(added)db.save(tuning);
            std::cout<<"projection_refresh added="<<added<<" blocks="<<copies<<" changed="<<changed<<"\n";
        };
        if(decode){
            const bool resident=std::getenv("P60_DEVICE_INPUT")!=nullptr;
            language::WordPlan head(source,cards,request,op.origin_lane(),db,tuning,op.routed()?&op.placement():nullptr,slots,false,
                                   resident?decoder->device_cursor():nullptr);
            std::ofstream tokens(argv[7]);
            using Clock=std::chrono::steady_clock;
            const auto started=Clock::now();
            const char *trace_path=std::getenv("P60_DECODER_TRACE");
            std::unique_ptr<StageTrace> trace;
            if(trace_path)trace=std::make_unique<StageTrace>(4);
            size_t queued=0;
            language::HostInput delivery(op.origin_lane(),!resident && !trace && request.prompt.size()>2);
            auto run=language::generate(request,0,[&](size_t a,int token,bool vote,int count){
                delivery.acquire();
                head.input(token,decoder->input().residual);
                delivery.uploaded(!vote && a>0);
                auto *sample=count?trace.get():nullptr;
                if(sample)sample->start(size_t(count-1));
                const auto *final_state=text_blocks.step(*decoder,sample,vote);
                if(!a && tune_front)projections();
                if(!a && tune_experts){
                    // All lanes have joined the origin, and the final hidden
                    // row lives outside the scratch and ranked transfer pages.
                    op.synchronize();
                    op.origin_lane().select();
                    if(op.routed())check(cudaMemcpy(ranks.data(),op.selected(),sizeof(Rank)*ranks.size(),cudaMemcpyDeviceToHost));
                    size_t added=op.routed()?ExpertCalibration::update(op,db,ranks,true):0;
                    added+=text_blocks.tune(db,true);
                    size_t rebound=op.routed()?ExpertCalibration::apply(op,db):0;
                    decoder->refresh_expert_choices();
                    for(auto &entry:text_blocks.stages){
                        if(!entry->moe->routed())continue;
                        rebound+=ExpertCalibration::apply(*entry->moe,db);
                        entry->block->refresh_expert_choices();
                    }
                    if(added)db.save(tuning);
                    std::cout<<"expert_refresh added="<<added<<" segments="<<rebound<<" blocks="<<copies<<" input=1\n";
                }
                if(!vote){
                    // Calibration and the first graph binding retain their
                    // boundary. Later inputs were loaded once on the owner.
                    if(!a || (!resident && !delivery.queued()))op.synchronize();
                    else ++queued;
                    return -1;
                }
                auto readout=sample?sample->open(op.origin_lane(),"word_and_readback",request.vocab):StageTrace::Mark{};
                const int id=head.predict(final_state);
                readout.close();
                if(sample)sample->collect(op.origin_lane());
                return id;
            },[&](int id,Clock::time_point,int){require(bool(tokens<<id<<'\n'),"token output");});
            run.write_times(argv[7]);
            const int last=run.last,count=run.count;
            const double ms=run.elapsed;
            plan<<std::setprecision(12)<<"native_text prompt="<<request.prompt.size()
                <<" generated="<<count<<" steps="<<run.intervals()
                <<" first_ms="<<run.first_ms(started)<<" duration_ms="<<ms
                <<" stop="<<(request.ended(last)?"eog":"limit")<<"\n";
            if(count>1)std::cout<<"greedy_window steps="<<count-1<<" duration_ms="<<ms
                                <<" tok_s="<<1000.*(count-1)/ms<<"\n";
            delivery.dump(plan);run.dump_thread(plan);
            if(resident)plan<<"input_cursor prompt="<<request.prompt.size()<<" queued="<<queued
                <<" readback="<<count<<" first_ms="<<run.first_ms(started)<<"\n";
            if(trace)trace->dump(trace_path,owner,int(rows),plan);
            head.dump(plan);
            tokens.close();require(bool(tokens),"text output");
            std::cout<<"greedy_decode prompt="<<request.prompt.size()<<" generated="<<count
                <<" stop="<<(request.ended(last)?"eog":"limit")<<" layers="<<copies<<"\n";
        }else run_rows(op.stream(),decoder?decoder->input().residual:op.x(),[&](size_t a){
            if(!decoder)op.step();
            auto output=decoder?text_blocks.step(*decoder):op.y();
            if(!a && tune_front)projections();
            return output;
        },[&]{
            if(op.routed())check(cudaMemcpyAsync(ranks.data(),op.selected(),sizeof(Rank)*ranks.size(),cudaMemcpyDeviceToHost,op.stream()));
            op.synchronize();
        },[&](size_t a,double sq){
            double total=0;
            std::set<int> active,distinct;
            std::vector<int> ids;
            for(auto &t:ranks){
                require(t.id>=0 && t.id<m.route.experts && distinct.insert(t.id).second && std::isfinite(t.weight),"route result");
                auto &slot=op.placement().placement.address[t.id];
                require(slot.device==t.slot.device && slot.byte_offset==t.slot.byte_offset && slot.local==t.slot.local,"mapping");
                ids.push_back(t.id);active.insert(slot.device);total+=t.weight;
            }
            std::cout<<"input="<<a+1<<" active_devices="<<active.size()<<" selected="<<ids.size()
              <<" changed="<<(a>0 && ids!=previous)<<" weight_sum="<<total<<" output_L2="<<std::sqrt(sq)<<"\n";
            previous=ids;
            if(tune_experts){
                auto added=op.routed()?ExpertCalibration::update(op,db,ranks):0;
                added+=text_blocks.tune(db);
                if(decoder)decoder->refresh_expert_choices();
                if(added)db.save(tuning);
                std::cout<<"expert_refresh added="<<added<<" input="<<a+1<<"\n";
            }
        });
        if(decoder){
            if(copies>1)plan<<"block "<<source.index()<<" mixer="<<(text_descriptor?text_shape.kind():"GDN")
                               <<" steps="<<decoder->tokens()<<" ops="<<decoder->program().ops.size()<<"\n";
            decoder->program().dump(plan);
            op.signal_report(plan);
            decoder->report_rows(plan);
            text_blocks.dump(plan);
            if(copies>1)std::cout<<"bound_blocks="<<copies<<" first="<<source.index()<<" final="
                <<text_blocks.stages.back()->index<<" router_diagnostic_layer="<<source.index()<<"\n";
            std::cout<<"decoder_positions="<<decoder->tokens()<<" nodes="<<decoder->program().ops.size()<<"\n";
        }else{
            op.program().dump(plan);
            op.signal_report(plan);
        }
        plan.close();require(bool(plan),"final execution plan");

    }catch(const std::exception&ex){std::cerr<<ex.what()<<"\n";return 1;}
}

