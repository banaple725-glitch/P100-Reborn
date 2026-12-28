#include "p60_tensor_prompt.cuh"
#include <iomanip>
namespace p60 { namespace tensor {
using Clock=std::chrono::steady_clock;
inline double ms(Clock::time_point from,Clock::time_point to){
    return std::chrono::duration<double,std::milli>(to-from).count();
}
int run(int argc,char **argv){
    auto start=Clock::now();
    require(argc>=12,"expected model, output, registry, identity, range, layout, attention, graphs, tune");
    std::string base=argv[1],dir=argv[2],registry=argv[3],key=argv[4];
    int lo=std::stoi(argv[5]),hi=std::stoi(argv[6]),front=std::stoi(argv[8]);
    bool channels=std::string(argv[7])=="channels",graphs=std::stoi(argv[9]),tune=std::stoi(argv[10]),chain=std::stoi(argv[11]);
    std::vector<int> fixed;
    for(int i=12;i<argc;++i)fixed.push_back(std::stoi(argv[i]));
    require(fixed.empty() || int(fixed.size())==lo && lo==hi,"fixed GPU list");
    language::Request req;req.read((dir+"/prompt.ids").c_str());
    auto file=std::make_unique<Catalog>(base,dir+"/weights.table");
    Shape s=file->shape;
    require(req.vocab==s.vocab && req.positions()<=size_t(s.capacity),"vocabulary or cache capacity");
    auto place=choose(s,int(req.prompt.size()),req.limit,lo,hi,fixed,front,channels);
    front=place.front;
    std::cout<<"PASCAL_TOPOLOGY count="<<place.cut.size()<<" front="<<front<<" devices=";
    for(auto &p:place.cut){
        std::cout<<p.device.id<<',';
        key+=".d"+std::to_string(p.device.id)+"-"+placement::bus_name(p.device.id)+"-"+std::to_string(p.device.cc);
    }
    std::cout<<std::endl;
    Selection select(key,registry,tune);
    Decoder dec(s,std::move(place),front,channels,select);
    auto plan_end=Clock::now();
    dec.load(*file,req);
    file.reset(); // no CPU-side parameter reader survives into prefill or decode
    auto loaded=Clock::now();
    const int block=dec.plan.staging.rows;
    auto panels=InputPlan::partition(int(req.prompt.size()),block,true);
    const bool calibrated=dec.bind(req,graphs,chain,!panels.batched && req.prompt.size()>1);
    dec.tape.profile=enabled("P60_TENSOR_STAGE_TIME");
    auto bound=Clock::now();
    const auto &plan=dec.tape.plan;
    int nodes=0,groups=0;
    for(auto &seg:plan.segments)if(seg.captured){nodes+=seg.end-seg.first;if(seg.joined_to<0)++groups;}
    std::cout<<"PASCAL_PLAN nodes="<<plan.ops.size()<<" captured="<<nodes<<" graphs="<<groups
             <<" tune_samples="<<select.measured<<" reused="<<select.reused<<std::endl;
    const auto input_begin=calibrated?loaded:bound;
    size_t begin=calibrated?1:0;
    std::vector<size_t> temporary(dec.n);
    int filled=0;
    uint64_t full_calls=0,full_rx=0,full_tx=0,paired_stages=0,lists=0;
    uint64_t local_calls=0,local_rows=0,local_rx=0,local_tx=0;
    // Only known input positions are processed in a panel. The last input
    // and every generated token always follow the native one-token plan.
    // Tuning can run the first real token eagerly. Recompute position 0
    // in the same input tile as the untuned plan. Otherwise calibration
    // would change the reduction order of all subsequent windows.
    if(panels.batched){
        begin=0;
        prompt::Prefill prefix(dec,panels.rows(0));
        prefix.apply(panels);
        paired_stages=prefix.paired_stages;lists=prefix.listed;
        full_calls=prefix.windows.full_calls;full_rx=prefix.windows.full_up;full_tx=prefix.windows.full_down;
        local_calls=prefix.windows.calls;local_rows=prefix.windows.rows;
        local_rx=prefix.windows.upload;local_tx=prefix.windows.download;
        for(int i=0;i<dec.n;++i)temporary[i]=prefix.work[i]->bytes;
        filled=panels.batched;
        begin=filled;
    }
    std::vector<int> ids;
    ids.reserve(req.limit);
    Clock::time_point prefilled;
    // A one-token calibration can already have produced the first vote.
    const bool primed=begin==req.prompt.size();
    auto generated=language::generate(req,primed?begin-1:begin,
        [&](size_t p,int,bool vote,int index){
            if(index)return dec.next(index-1);
            if(!primed){
                dec.tape.prefix(dec.tail,vote);
                if((p&4095)==4095){dec.sync();std::cout<<"PREFILL "<<p+1<<"/"<<req.prompt.size()<<std::endl;}
            }
            if(!vote)return -1;
            dec.sync();prefilled=Clock::now();
            if(!primed){dec.tape.vote(dec.tail);dec.sync();}
            return *dec.result.get<int>();
        },[&](int id,Clock::time_point,int){ids.push_back(id);});
    int id=generated.last,intervals=generated.intervals();
    double elapsed=generated.arrivals.back(),rate=elapsed>0?1000.*intervals/elapsed:0;
    const auto first=generated.first;
    double pre=ms(input_begin,prefilled),ttft=generated.first_ms(input_begin);
    std::cout<<std::fixed<<std::setprecision(6)
             <<"PASCAL_TIMING input="<<req.prompt.size()<<" prefill_ms="<<pre<<" ttft_ms="<<ttft
             <<" output="<<ids.size()<<" intervals="<<intervals<<" decode_ms="<<elapsed
             <<" tok_s="<<rate<<" stopped="<<req.ended(id)<<std::endl;
    if(select.measured)select.db.save(registry);
    std::ofstream tokens(dir+"/output.ids"),program(dir+"/layer.plan");
    for(int token:ids)tokens<<token<<'\n';
    generated.write_times(dir+"/output.ids");
    generated.dump_thread(program);
    program<<"return_shape columns="<<s.H<<" expert_sources="<<dec.n<<" mixer_sources="<<dec.attn
           <<" vector="<<dec.quads<<" publish="<<dec.push<<" normalized="<<dec.fold_rms
           <<" expert_capacity="<<relay::ReturnShape::bucket(dec.n)
           <<" mixer_capacity="<<relay::ReturnShape::bucket(dec.attn)<<"\n";
    program<<"input_binding requested="<<tune<<" materialized="<<calibrated
           <<" restored="<<select.restored<<" measurements="<<select.measured<<"\n";
    dec.plan.staging.dump(program);
    program<<"listed_feed groups="<<lists<<"\n";
    program<<"independent_feed pairs="<<paired_stages<<"\n";
    if(filled && dec.plan.staging.early){
        const bool reuse=dec.plan.staging.reuse,compact=dec.plan.staging.compact;
        const auto &x=dec.plan.cut.front();
        program<<"bundled_kv enabled="<<int(reuse && !compact && x.history.full && attention::vector_workspace() && attention::wide_loads())<<"\n";
        program<<"causal_wave shared_bytes="<<(compact?sizeof(attention::SmallPrefixWorkspace):
               reuse && attention::vector_workspace()?sizeof(attention::VectorPrefixWorkspace):reuse?sizeof(attention::PrefixWorkspace<false,false,true>):sizeof(attention::PrefixWorkspace<false,false>))
               <<" rows="<<attention::wave_rows(x.device.id,x.group.size,x.history.full!=0,reuse,compact)
               <<" reuse="<<reuse<<" stream_mixers="<<dec.plan.staging.mixers<<" stream_experts="<<dec.plan.staging.experts<<"\n";
    }
    dec.tape.dump(program);
    dec.token.dump(program,"decode");
    if(filled)dec.input.dump(program,"prefix");
    for(const auto &cut:dec.plan.cut)cut.decode.dump(program,"decode_workspace");
    for(const auto &cut:dec.plan.cut)if(cut.prefix.bytes)cut.prefix.dump(program,"prefill_workspace");
    panels.dump(program);
    program<<"request_price input="<<req.prompt.size()<<" output_budget="<<dec.plan.decode_budget
           <<" decode_us="<<dec.plan.cost<<" prefix_link_us="<<dec.plan.prefix_link_us
           <<" projected_rank_rows="<<dec.plan.prefix_ranks
           <<" prefix_attention_us="<<dec.plan.prefix_attention_us
           <<" prefix_expert_us="<<dec.plan.prefix_expert_us
           <<" objective="<<dec.plan.objective<<"\n";
    for(const auto &b:dec.plan.bids)
        program<<"device_bid devices="<<b.devices<<" front="<<b.front<<" decode_us="<<b.decode
               <<" prefix_us="<<b.prefix<<" overlap_us="<<b.overlap<<" panel="<<b.rows<<" window_owners="<<b.local
               <<" full_layers="<<b.full<<" replica_bytes="<<b.kv_temporary<<" objective="<<b.total<<"\n";
    for(const auto &part:dec.plan.cut){
        const auto &device=part.device;
        program<<"link_price device="<<device.id<<" root="<<device.root
               <<" endpoint_bytes_us="<<device.link_bytes_us<<" upstream_bytes_us="<<device.root_bytes_us
               <<" expert_us="<<part.compute<<" front_us="<<part.front_time
               <<" relay_us="<<part.relay<<"\n";
    }
    const auto &fold=dec.plan.cut.front().fold;
    program<<"prefill_fold team="<<fold.team<<" upload="<<fold.upload<<" local="<<fold.local<<" retain="<<fold.retain<<" keep="<<fold.keep<<" duplex="<<fold.duplex<<" warp="<<enabled("P60_TENSOR_WARP_PREFIX")<<"\n";
    const auto &history=dec.plan.cut.front().history;
    const auto &splits=history.parts;
    program<<"vocabulary_vote mode=owner entries="<<dec.n<<" tile="<<language::Readout::tile()
           <<" fused="<<language::Readout::compact()<<"\n";
    if(filled)program<<"prefill_fusion gate="<<dec.plan.cut.front().projection.pair
                       <<" ahead="<<enabled("P60_TENSOR_KV_AHEAD")<<"\n";
    program<<"history_parts full="<<splits.full<<" sliding="<<splits.sliding
           <<" full_group="<<history.full<<" sliding_group="<<history.sliding
           <<" rows="<<history.rows<<" update="<<history.update<<" lanes="<<history.lanes
           <<" specialized="<<history.specialized<<"\n";
    if(std::getenv("P60_ARRIVAL_ORDER"))
        program<<"arrival_order front="<<dec.read_front.moved<<" expert="<<dec.read_expert.moved
               <<" head="<<dec.read_word.moved<<" total="<<dec.attn+2*dec.n<<"\n";
    if(std::getenv("P60_BRANCH_ORDER") || std::getenv("P60_OWNER_LAST"))
        program<<"branch_order front="<<dec.fronts.changed<<" expert="<<dec.expert_work.changed
               <<" head="<<dec.word_work.changed<<" front_last="<<(dec.fronts.order.size()>1 && !dec.fronts.order.back())
               <<" moe_last="<<(dec.expert_work.order.size()>1 && !dec.expert_work.order.back())<<"\n";
    if(dec.tape.profile){
        dec.tape.trace.dump(dir,dec.cards.front()->id,s.capacity,program);
        if(filled)dec.prompt_trace.dump(dir,dec.cards.front()->id,filled,program,"prefill-stage.tsv");
    }
    std::ofstream f(dir+"/metrics.json");
    f<<std::setprecision(12)<<"{\n\"timing_unit\":\"ms\",\"planning_ms\":"<<ms(start,plan_end)
     <<",\"load_ms\":"<<ms(plan_end,loaded)<<",\"binding_ms\":"<<ms(loaded,bound)
     <<",\"selection_ms\":"<<select.calibration_ms<<",\"tune_samples\":"<<select.measured
     <<",\"restored\":"<<select.restored<<",\"reused\":"<<select.reused<<",\"includes_first_token_tuning\":"<<(calibrated?"true":"false")
     <<",\"tuning_prefix_recomputed\":"<<int(calibrated && filled>0)<<",\"tiled_prompt_tokens\":"<<filled<<",\"prefill_block\":"<<block
     <<",\"local_prefix\":{\"calls\":"<<full_calls<<",\"layer_rows\":"<<full_calls*block
     <<",\"d2h_bytes\":"<<full_tx<<",\"h2d_bytes\":"<<full_rx<<"}"
     <<",\"local_window\":{\"calls\":"<<local_calls<<",\"layer_rows\":"<<local_rows
     <<",\"d2h_bytes\":"<<local_tx<<",\"h2d_bytes\":"<<local_rx<<"}"
     <<",\"prefill_ms\":"<<pre<<",\"prefill_tok_s\":"<<(1000.*req.prompt.size()/pre)
     <<",\"ttft_ms\":"<<ttft<<",\"cold_first_ms\":"<<ms(start,first)<<",\"first_head_ms\":"<<ms(prefilled,first)
     <<",\"decode_ms\":"<<elapsed<<",\"intervals\":"<<intervals<<",\"decode_tok_s\":"<<rate
     <<",\"expert_layout\":\""<<(channels?"channels":"experts")<<"\",\"attention_cards\":"<<front
     <<",\"v2\":{\"nodes\":"<<plan.ops.size()<<",\"segments\":"<<plan.segments.size()
     <<",\"captured_nodes\":"<<nodes<<",\"graph_groups\":"<<groups
     <<",\"graph_edges\":"<<dec.tape.captured_edges<<",\"device_edges\":"<<dec.tape.embedded<<",\"combined\":"<<dec.tape.combined<<"},\n\"topology_estimate_us\":"<<dec.plan.cost
     <<",\"placements\":[";
    int n=0;
    for(auto &pair:dec.plan.attempts){
        if(n++)f<<',';
        f<<"["<<pair.first<<","<<pair.second<<"]";
    }
    f<<"],\"devices\":[";
    for(auto &card:dec.cards){
        auto &c=*card;auto &p=c.part;
        size_t free=0,total=0;check(cudaSetDevice(c.id));check(cudaMemGetInfo(&free,&total));
        if(c.index)f<<',';
        f<<"{\"id\":"<<c.id<<",\"sm\":"<<c.cc<<",\"resident_weight_bytes\":"<<c.weights
         <<",\"replicated_prompt_bytes\":"<<(c.index && fold.local?s.layers*(12ull*s.H+2ull*s.H*s.E+4ull*s.E):0)
         <<",\"window_replica_bytes\":"<<p.local_window.parameters
         <<",\"mx_exact\":"<<c.expanded<<",\"mx_rounded\":"<<c.counters[2]<<",\"mx_underflow\":"<<c.counters[3]
         <<",\"mx_overflow\":"<<c.counters[4]<<",\"mx_invalid_scale\":"<<c.counters[5]
         <<",\"bf16_to_fp16\":"<<c.converted<<",\"bf16_rounded\":"<<c.counters[1]
         <<",\"resident_kv_bytes\":"<<c.cache<<",\"scratch_bytes\":"<<c.scratch<<",\"prefill_workspace_bytes\":"<<temporary[c.index]
         <<",\"device_used_bytes\":"<<total-free<<",\"device_total_bytes\":"<<total
         <<",\"expert\":["<<p.expert.start<<","<<p.expert.size<<"],\"channels\":["<<p.channel.start<<","<<p.channel.size
         <<"],\"groups\":["<<p.group.start<<","<<p.group.size<<"],\"vocabulary\":["<<p.word.start<<","<<p.word.size<<"]}";
    }
    f<<"]}\n";
    require(f && tokens && program,"results write");
    return 0;
}
}}
int main(int argc,char **argv){
    try{return p60::tensor::run(argc,argv);}
    catch(const std::exception &e){std::cerr<<"Pascal tensor decoder: "<<e.what()<<'\n';return 1;}
}

