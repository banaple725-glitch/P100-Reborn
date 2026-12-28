#pragma once
#include "p60_boundaries.cuh"
#include "p60_hybrid_checkpoint.cuh"
#include "p60_word_plan.cuh"
#include "p60_wide_hybrid.cuh"
#include "p60_panel_tuning.cuh"
#include "p60_expert_tuning.cuh"
#include <chrono>
#include <iomanip>
#include <iostream>

namespace p60 {namespace hc {
inline void generate_hybrid(const char *model,const std::string &path,const std::string &pattern,
        const language::Request &request,const PleConfig &ple,std::ifstream &file,
        std::ostream &plan,std::vector<std::unique_ptr<HybridBlock>> &blocks,
        const std::vector<Device> &cards,Registry &db){
    require(!blocks.empty() && pattern.size()==blocks.size() && size_t(ple.layer)<blocks.size(),"invalid hybrid span");
    const auto &lane=blocks.front()->lane();
    lane.select();
    auto *first=blocks.front()->attn->residual();
    auto *hidden=blocks.at(ple.layer)->attn->residual();
    // Price the projection against measured host paths. Use only the
    // committed topology and leave the first recurrent group undisturbed.
    auto word_cards=cards;
    int worker=-1;
    if(ple.layer>0 && blocks.front()->four && std::getenv("P60_PLE_WORKER")){
        const auto &layout=blocks.front()->expert->placement();
        const uint64_t share=((40ull<<20)+4096+40960+blocks.size()-1)/blocks.size();
        double best=0;
        int slot=-1;
        for(int j=1;j<int(cards.size());++j){
            const auto &d=cards[j];
            if(blocks.front()->four->uses(d.id) || d.bytes_us<=0 || d.host_bytes_us<=0)continue;
            if(d.remaining()<layout.occupied(d.id,cards.front().id)+share)continue;
            const double relay=std::max(45056./d.host_bytes_us,
                d.host_median+(45056.-double(d.host_reference))/d.host_bytes_us);
            const double cost=double(40ull<<20)/d.bytes_us+relay+
                std::max(0.,d.host_p90-d.host_median)+d.launch_us;
            if(slot<0 || cost<best){best=cost;slot=j;}
        }
        if(slot>=0){
            worker=word_cards[slot].id;
            word_cards[slot].state+=share;
        }
    }
    TokenPath path_in(model,ple,lane,file,first,hidden,request.epsilon,db,worker);
    std::unique_ptr<Window> final;
    {
        auto norm=tensor<float>(file,ple.head[0],8192);
        auto reduce=tensor<half>(file,ple.head[1],8192*256);
        auto expand=tensor<half>(file,ple.head[2],8192*256);
        final=std::make_unique<Window>(lane,Weights{norm.data(),reduce.data(),expand.data(),request.epsilon},
            db,false,false,blocks.back()->result(),nullptr,nullptr,true);
    }
    path_in.dump(plan);final->program().dump(plan);
    const int stripe=final->row_stripe();
    int panels=final->panel_count();
    size_t same=1,receipts=0;
    for(const auto &block:blocks){
        receipts+=block->ffn->receives();
        panels+=block->attn->panel_count()+block->ffn->panel_count();
        same+=block->attn->row_stripe()==stripe;
        same+=block->ffn->row_stripe()==stripe;
    }
    require(same==1+2*blocks.size(),"inconsistent HC stripes in hybrid path");
    plan<<"hc_receipts "<<receipts<<"\n";
    plan<<"hc_panels "<<panels<<"\n";
    plan<<"hc_stripe "<<stripe<<" "<<same<<"\n";
    FileBank vocab(model,(path+"/layer.map").c_str());
    language::WordPlan words(vocab,word_cards,request,lane,db,nullptr,
                            &blocks.front()->expert->placement(),blocks.size(),true);
    const bool linked=std::getenv("P60_LINK_OWNER")!=nullptr;
    BlockFlow flow;
    const int horizon=int(ple.position+request.positions());
    for(int i=0;i<int(blocks.size());++i){
        const auto &b=*blocks[i];
        const MixerSpec mixer=b.attention?b.attention->mixer():
                MixerSpec{Attention::GDN,32,16,128,horizon,1.f/std::sqrt(128.f)};
        require(mixer.recurrent()==(pattern[i]=='G'),"inconsistent bound mixer");
        flow.add(mixer,FeedSpec::routed(b.expert->spec()),i==ple.layer);
    }
    const auto complete=flow.compile(true,linked);
    complete.dump(plan,"decode");
    if(linked){
        for(auto &b:complete.blocks)
            blocks[b.index]->connect(b.link?blocks[b.index+1].get():nullptr);
    }
    std::ofstream ids(path+"/output.ids");
    using Clock=std::chrono::steady_clock;
    std::unique_ptr<StageTrace> timing;
    if(std::getenv("P60_STAGE_PROFILE"))timing=std::make_unique<StageTrace>();
    std::unique_ptr<BoundaryTrace> boundaries;
    if(auto arg=std::getenv("P60_TRACE_BOUNDARIES"))boundaries=std::make_unique<BoundaryTrace>(path,std::stoul(arg));
    const auto input=flow.compile(BlockFlow::keep_output() || timing || boundaries,linked);
    PhasePlan phases;
    const char *block_arg=std::getenv("P60_PANEL_WIDTH");
    const auto panels_in=InputPlan::partition(int(request.prompt.size()),
                block_arg?std::atoi(block_arg):int(request.prompt.size()),false);
    panels_in.dump(plan);
    const int final_width=panels_in.tail;
    const size_t final_start=panels_in.final_start();
    auto issue_blocks=[&](Submit q,const BlockFlow::Schedule &selected){
        for(const auto &b:selected.blocks){
            if(b.input)path_in.apply(q);
            if(b.experts)blocks[b.index]->step(timing.get(),q);
            else blocks[b.index]->write_history(q);
        }
    };
    if(!timing)phases.bind(complete,input,request.prompt.size()>1,[&]{
        if(blocks.back()->attention)
            blocks.back()->attention->prepare_writes(std::getenv("P60_TILE_ATTENTION")!=nullptr);
    },[&](StepPlan &s,const BlockFlow::Schedule &b){issue_blocks(Submit{&s},b);});
    std::unique_ptr<dense::Fp32Projection> math;
    std::unique_ptr<sparse::TilePrompt> tiles,first_tile;
    int first_sparse=-1;
    if(auto flag=std::getenv("P60_PROMPT_GATES")){
        require(panels_in.terminal_vector(8) && phases.decode.ready,
                "paired prompt mode requires a compiled short MMVF batch");
        StepPlan::Versions variants;
        const std::string phase(flag);
        if(auto policy=std::getenv("P60_PROMPT_MATH")){
            const bool batched=std::string(policy)=="tile";
            const bool scalar=batched || std::string(policy)=="both";
            const int width=batched?final_width:1;
            require(scalar || std::string(policy)=="router","invalid FP32 phase policy");
            math=std::make_unique<dense::Fp32Projection>(lane,scalar,blocks.front()->expert->spec().hidden,width);
            plan<<"phase_gemm router="<<blocks.size()<<" scalar="<<(scalar?blocks.size():0)<<" columns=1 scalar_width="<<width<<"\n";
        }
        if(std::getenv("P60_TILE_ATTENTION")){
            require(linked && math,"prompt tiles need captured owner phases");
            int count=0;
            for(auto &b:blocks)if(b->attention){
                if(!tiles)tiles=std::make_unique<sparse::TilePrompt>(lane,b->attention->capacity(),final_width);
                require(b->lane().stream==lane.stream,"shared tile workspace needs a single owner stream");
                if(!count && boundaries){
                    first_sparse=int(&b-&blocks[0]);
                    first_tile=std::make_unique<sparse::TilePrompt>(lane,b->attention->capacity(),final_width);
                }
                ++count;
            }
            require(count>0,"tile plan without sparse blocks");
            plan<<"attention_tile rms=64 parts="<<tiles->parts<<" workspace="<<tiles->scratch.bytes<<" blocks="<<count<<"\n";
        }
        for(auto &b:blocks)if(b->expert){
            auto *workspace=first_sparse>=0 && b==blocks[first_sparse]?first_tile.get():tiles.get();
            if(linked && math)b->specialize_entry(variants,*math,workspace);
            b->expert->prompt_gates(variants,phase!="routed",phase!="shared",phase=="mmvf",phase=="indexed",math.get(),linked);
        }
        phases.specialize(variants,final_start>0);
        plan<<"phase_graphs gate="<<phase<<" bound="<<variants.size()<<"\n";
    }
    language::HostInput delivery(lane,request.prompt.size()>1 && worker<0 && !timing && !boundaries);
    std::unique_ptr<wide::Prefix> prefix;
    if(final_start && panels_in.block>8 && std::getenv("P60_WIDE_PREFIX")){
        require(panels_in.block<=1024,"wide prefix workspace bound");
        prefix=std::make_unique<wide::Prefix>(model,path,file,cards,blocks,ple,panels_in.block,request.epsilon,plan);
    }
    const auto start=Clock::now();
    backend::TableTask table_task;
    path_in.prepare_input(table_task,prefix!=nullptr);
    input.dump(plan,"prefix");
    size_t evaluated=0;
    if(prefix){
        evaluated=panels_in.submit(true,[&](InputPlan::Batch tile){
            require(tile.count==panels_in.block,"partial fixed input tile");
            prefix->advance(blocks,input,path_in,request.prompt.data()+tile.offset,words.embedding_table(),
                            tile.offset,boundaries.get());
        });
        plan<<"wide_prefix positions="<<evaluated<<" elapsed_ms="
            <<std::chrono::duration<double,std::milli>(Clock::now()-start).count()<<"\n";
    }
    table_task.finish(plan);
    auto run=language::generate(request,evaluated,[&](size_t t,int token,bool vote,int){
        if(timing)timing->start(t);
        delivery.acquire();
        words.input(token,first);
        path_in.begin(token);
        delivery.uploaded(!vote);
        if(phases.decode.ready)phases.select(vote,t<request.prompt.size(),t<final_start).run();
        else issue_blocks({},complete);
        if(boundaries && boundaries->active(t)){
            if(first_tile && t>=final_start && t<request.prompt.size()){
                size_t parts=size_t(first_tile->parts)*16;
                boundaries->save(lane,first_sparse,t,"partition",{
                    {"parts",first_tile->values(),parts*256*4},
                    {"meta",first_tile->stats(),parts*8}});
            }
            path_in.observe(*boundaries,t);
            blocks.front()->expert->observe(*boundaries,0,t);
            auto save=[&](int i,const char *edge,const Window &w){
                boundaries->save(lane,i,t,edge,{{"normal",w.normalized(),8192*4},
                                                {"mixed",w.activation(),2048*4}});
            };
            for(int i=0;i<int(blocks.size());++i){
                save(i,"attn",*blocks[i]->attn);save(i,"ffn",*blocks[i]->ffn);
                if(i<8 && blocks[i]->attention)blocks[i]->attention->observe(*boundaries,i,t);
                if(i<8)boundaries->save(lane,i,t,"branch",{
                    {"mix",blocks[i]->attn->branch_result(),2048*4},
                    {"feed",blocks[i]->expert->y(),2048*4},
                    {"result",blocks[i]->result(),8192*4}});
            }
        }
        if(!vote){
            if(!delivery.queued()){lane.select();check(cudaStreamSynchronize(lane.stream));}
            if(timing)timing->collect(lane);
            return -1;
        }
        final->prepare();
        const int id=words.predict(final->activation());
        if(timing)timing->collect(lane);
        return id;
    },[&](int id,Clock::time_point,int){require(bool(ids<<id<<'\n'),"word output");});
    run.write_times(path+"/output.ids");
    path_in.dump_reads(plan);
    delivery.dump(plan);run.dump_thread(plan);
    const int count=run.count,last=run.last;
    const double ms=run.elapsed,prefill=run.first_ms(start);
    ids.close();require(bool(ids),"closing output IDs");
    for(auto &b:blocks)if(b->expert)b->expert->signal_report(plan);
    for(auto &b:blocks)if(b->four)b->four->report(plan);
    for(auto &b:blocks)if(b->attention)b->attention->memory_report(plan);
    if(linked){
        size_t n=0,parts=0,runs=0,expert_edges=0,field_edges=0;
        for(const auto &b:blocks){n+=b->captured;parts+=b->parts;runs+=b->launches;}
        for(const auto &b:blocks){expert_edges+=b->local_expert;field_edges+=b->local_gdn;}
        plan<<"owner_links expert_edges="<<expert_edges<<" gdn_edges="<<field_edges<<" segments="<<parts<<" graphs="<<2*blocks.size()
            <<" nodes="<<n<<" launches="<<runs<<"\n";
    }
    if(boundaries)boundaries->dump(plan);
    phases.dump(plan);
    if(phases.history.ready){
        if(blocks.back()->attention)blocks.back()->attention->report_writes(plan);
    }
    words.dump(plan);
    if(const auto *file=std::getenv("P60_PANEL_REGISTRY")){
        ExpertCalibration::Summary experts;
        for(auto &b:blocks)if(b->expert)experts.inspect(*b->expert,db);
        if(std::getenv("P60_TUNE_BANKS")){
            for(auto &b:blocks)if(b->expert)experts.learned+=ExpertCalibration::current(*b->expert,db,true);
        }
        experts.dump(plan);
        dense::PanelTrials trials{db,plan};
        trials.visit(path_in.program());
        for(auto &b:blocks){
            if(b->four)trials.visit(b->four->p);
            if(b->attention)trials.visit(b->attention->program());
        }
        trials.finish(file,experts.learned!=0);
        lane.select();
    }
    if(timing)timing->dump(path,lane.device,int(ple.position+request.positions()),plan);
    // Report live allocations only. No checkpoint buffer is allocated
    // and no generation step is invoked on the ordinary text path.
    HybridCheckpoint state(blocks,path_in);
    state.report(plan);
    plan<<std::setprecision(12)<<"hybrid_text prompt="<<request.prompt.size()<<" generated="<<count
        <<" steps="<<count-1<<" duration_ms="<<ms<<" first_ms="<<prefill
        <<" stop="<<(request.ended(last)?"eog":"limit")<<" layers="<<pattern.size()<<"\n";
    std::cout<<"HYBRID_TEXT layers="<<pattern.size()<<" devices="<<cards.size()
             <<" prompt="<<request.prompt.size()<<" generated="<<count
             <<" steps="<<count-1<<" duration_ms="<<ms<<" first_ms="<<prefill
             <<" stop="<<(request.ended(last)?"eog":"limit")<<"\n";
}
}}