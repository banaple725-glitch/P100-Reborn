#pragma once
#include "p60_block.cuh"
#include "p60_expert_tuning.cuh"
namespace p60 {
// A range of consecutive text decoder blocks. Each has its own persistent
// history and expert graph. Only within the same ordinal may a block bind
// the previous residual storage by reference.
struct TextSpan {
    struct Entry {
        int index;
        bool recurrent;
        TextRecurrent gdn{};
        TextAttention gqa{};
        std::unique_ptr<FileBank> source;
        std::unique_ptr<ExpertExecutor> moe;
        std::unique_ptr<DecoderBlock> block;
        Graph incoming;
        int prev_seg=-1,next_seg=-1;
        int positions()const{return recurrent?gdn.capacity:gqa.capacity;}
        uint64_t bytes(int h)const{return recurrent?gdn.resident_bytes(h):gqa.resident_bytes(h);}
    };
    DecoderStreams streams; // Outlives all member lanes and the initial executor.
    const bool chain=std::getenv("P60_CHAIN_GRAPHS")!=nullptr;
    int first;
    std::vector<std::unique_ptr<Entry>> stages;
    uint64_t extra=0,fixed_bytes=0;
    size_t routed_count=0;
    FileBank *routed_sample=nullptr;
    void account(FileBank &source){
        if(source.is_dense()){
            uint64_t bytes=fixed_layout(source.dense_spec()).memory.owner;
            require(fixed_bytes<=UINT64_MAX-bytes,"resident FFN extent");
            fixed_bytes+=bytes;
            return;
        }
        if(!routed_sample)routed_sample=&source;
        const auto &m=source.spec(),&reference=routed_sample->spec();
        // Only repeated routed banks share an equal placement budget. A
        // dense neighbour can have its own widths, layout and activation.
        require(m.intermediate==reference.intermediate &&
                m.route.experts==reference.route.experts && m.route.k==reference.route.k &&
                m.shared_width==reference.shared_width && m.shared_gate==reference.shared_gate &&
                m.shared_sigmoid==reference.shared_sigmoid && m.router==reference.router &&
                m.route.selection_bias==reference.route.selection_bias &&
                m.native_branches==reference.native_branches && m.packed_routed==reference.packed_routed,
                "incompatible routed bank layout");
        ++routed_count;
    }
    BlockFlow::Schedule token,input;
    bool connected=false;
    explicit TextSpan(const char *weights,const char *map,FileBank &initial,int positions):first(initial.index()){
        account(initial);
        auto descriptor=std::getenv("P60_BLOCK_LIST");
        if(!descriptor)return;
        require(positions>0,"missing initial decoder block");
        const auto &reference=initial.spec();
        std::istringstream all(descriptor);
        std::string line;
        while(std::getline(all,line)){
            auto item=std::make_unique<Entry>();
            std::istringstream record(line);
            std::string type,spec;
            require(bool(record>>item->index>>type) && item->index==first+1+int(stages.size()) &&
                    (type=="GQA" || type=="GDN" || type=="MQA" || type=="MHA"),"nonconsecutive decoder layers");
            std::getline(record,spec);
            item->recurrent=type=="GDN";
            if(item->recurrent)item->gdn=TextRecurrent::parse(spec);
            else{
                item->gqa=TextAttention::parse(spec);
                require(type==item->gqa.kind(),"KV head sharing differs from model description");
            }
            item->source=std::make_unique<FileBank>(weights,std::string(map)+"."+std::to_string(item->index));
            const auto &m=item->source->spec();
            require(item->source->index()==item->index && item->positions()==positions &&
                    m.hidden==reference.hidden,"incompatible residual or position range");
            account(*item->source);
            // No allocation for the linked input on this device.
            const uint64_t n=item->bytes(m.hidden)-m.page();
            require(extra<=UINT64_MAX-n,"decoder memory range");extra+=n;
            stages.emplace_back(std::move(item));
        }
        require(!stages.empty(),"empty continuation plan");
    }
    void bind(DecoderBlock &first_block,int owner,const std::vector<Device> &cards,
              const Registry &db,ReturnPolicy policy,RouterBinary *binary,size_t request_positions=0){
        BlockFlow flow;
        flow.add(first_block.m,first_block.ex.feed());
        for(auto &t:stages)flow.add(t->recurrent?t->gdn.mixer():t->gqa.mixer(),t->source->feed());
        token=flow.compile(true,chain);
        input=flow.compile(BlockFlow::keep_output(),chain);
        auto *previous=&first_block;
        int layer=1;
        for(auto &t:stages){
            auto &file=*t->source;
            const auto &m=file.spec();
            t->moe=std::make_unique<ExpertExecutor>(m,owner,cards,file.view(),db,true,policy,binary,&streams);
            const auto &mixer=token.at(layer++);
            auto out=file.read_tensor<half>("attention_output",Scalar::F16,size_t(mixer.dim)*mixer.heads*m.hidden);
            auto norm=file.read_tensor<float>("norm_after",Scalar::F32,m.hidden);
            const BlockWeights w{out.data(),norm.data(),t->recurrent?t->gdn.eps:t->gqa.eps};
            t->block=std::make_unique<DecoderBlock>(*t->moe,mixer,w,db,true,&file,
                        t->recurrent?nullptr:&t->gqa,t->recurrent?&t->gdn:nullptr,previous->local_result(owner,m.hidden),request_positions);
            previous=t->block.get();
        }
    }
    const float *step(DecoderBlock &initial,StageTrace *trace=nullptr,bool output=true){
        auto *previous=&initial;
        if(chain && !connected && initial.tokens()==1){
            // No extra work for a one-position input. The first position
            // uses the individual graphs so calibration can still rebind.
            initial.ex.connect_banks();
            for(auto &t:stages){
                t->moe->connect_banks();
                previous->attach_after_rows();
                previous->connect(*t->block,t->incoming);
                t->prev_seg=previous->back.id;t->next_seg=t->block->entry().id;
                previous=t->block.get();
            }
            previous->attach_after_rows();
            connected=true;
            previous=&initial;
        }
        if(!trace && initial.tokens()==1 && !lowered){
            lowered=true;
            phases.bind(token,input,!output && !stages.empty(),
                [&]{stages.back()->block->prepare_writes();},
                [&](StepPlan &s,const BlockFlow::Schedule &b){issue(initial,nullptr,Submit{&s},b);});
        }
        if(trace || !phases.decode.ready)return issue(initial,trace,{},token);
        auto &selected=phases.select(output,!output);
        selected.run();
        if(&selected==&phases.history)return nullptr;
        return stages.empty()?initial.output():stages.back()->block->output();
    }
    PhasePlan phases;
    bool lowered=false;
    const float *issue(DecoderBlock &initial,StageTrace *trace,Submit q,const BlockFlow::Schedule &schedule){
        auto *previous=&initial;
        bool done=false;
        for(const auto &t:stages){
            // Without a row team the incoming graph contains the whole
            // mixer and router. Do not use it on a state-only boundary.
            const bool detach=t.get()==stages.back().get() && !schedule.blocks.back().feed && !t->block->team.active();
            auto edge=(detach || !t->incoming.exec)?nullptr:&t->incoming;
            previous->issue_block(done,edge,trace,t->block->team.rows,q);
            done=edge!=nullptr;
            previous=t->block.get();
        }
        previous->issue_block(done,nullptr,trace,0,q,schedule.blocks.back().feed);
        return previous->output();
    }
    size_t tune(Registry &db,bool defer=false){
        size_t added=0;
        for(auto &t:stages){
            auto &op=*t->moe;
            if(!op.routed())continue;
            added+=ExpertCalibration::current(op,db,defer);
            if(!defer)t->block->refresh_expert_choices();
        }
        return added;
    }
    void dump(std::ostream &out)const{
        phases.dump(out);
        token.dump(out,"decode");
        if(phases.history.ready){input.dump(out,"prefix");stages.back()->block->report_writes(out);}
        if(!stages.empty())out<<"decoder_streams "<<streams.handles.size()<<" blocks="<<1+stages.size()<<"\n";
        int parent=first;
        for(const auto &item:stages){
            if(chain)out<<"graph_link "<<parent<<" "<<item->index<<" from="<<item->prev_seg
                <<" to="<<item->next_seg<<" owner="<<int(item->block->linked_owner)<<" captured="<<(item->incoming.exec!=nullptr)<<" first_position=1\n";
            out<<"link "<<parent<<" "<<item->index<<" via=same_device_stream buffer=residual.out\n";
            out<<"block "<<item->index<<" mixer="<<(item->recurrent?"GDN":item->gqa.kind())
               <<" steps="<<item->block->tokens()<<" ops="<<item->block->program().ops.size()<<"\n";
            item->block->program().dump(out);
            item->moe->signal_report(out);
            item->block->report_rows(out);
            parent=item->index;
        }
    }
};
}
