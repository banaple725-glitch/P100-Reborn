#include "p60_hybrid_text.cuh"
#include <iostream>
using namespace p60;
namespace {
void write_output(std::ofstream &out,const float *src,size_t n){
    std::vector<float> v(n);
    check(cudaMemcpy(v.data(),src,n*sizeof(float),cudaMemcpyDeviceToHost));
    require(bool(out.write(reinterpret_cast<const char*>(v.data()),n*sizeof(float))),"HC output write failed");
}
}
int main(int argc,char **argv){
    try{
        const bool moe=argc>=17 && argc<=19;
        const bool automatic_branch=(argc==14 || moe) && std::string(argv[9])=="@gdn";
        require(argc==12 || automatic_branch,"usage: p60_hc model device gamma down up eps count input branch destination publish [offsets state [bank cards auto_limit [layers]]]");
        const int layers=argc>=18?std::stoi(argv[17]):1;
        const size_t count=std::stoull(argv[7]);
        require(layers>0 && count>0,"empty span");
        const std::string pattern=argc==19?argv[18]:std::string(layers,automatic_branch?'G':'H');
        require(pattern.size()==size_t(layers) && (argc!=19 || pattern.find_first_not_of("GS")==std::string::npos),"invalid layer map");
        const bool gdn=automatic_branch;
        const float eps=std::stof(argv[6]);
        std::ifstream file(argv[1],std::ios::binary),input;
        const std::string path=argv[10];
        const bool text=argc==19 && std::string(argv[8])=="@text";
        const bool link=text && std::getenv("P60_HC_CHAIN");
        language::Request request;
        hc::PleConfig ple;
        if(text){
            request.read((path+"/prompt.ids").c_str());
            ple.read(path+"/ple.map");
            require(count==request.positions() && request.epsilon==eps && ple.eos<request.vocab,"request geometry");
        }else input.open(argv[8],std::ios::binary);
        const bool residual=std::string(argv[9])!="-",publish=std::stoi(argv[11])!=0;
        std::ifstream branch,initial;
        std::ofstream plan(path+"/layer.plan"),result,projected,feed,feed_raw,moe_out,next;
        std::ofstream out,raw;
        if(!text){
            out.open(path+"/mixed.f32",std::ios::binary);
            raw.open(path+"/raw.f32",std::ios::binary);
        }
        require(file && plan && (text || (input && out && raw)),"HC files");
        if(residual && !text){
            if(!gdn)branch.open(argv[9],std::ios::binary);
            next.open(path+"/next.f32",std::ios::binary);
            require((gdn || branch) && next,"HC branch input or output");
        }
        const bool restored=gdn && std::string(argv[13])!="-";
        if(restored)initial.open(argv[13],std::ios::binary);
        std::ifstream offsets_in;
        if(text && restored){
            offsets_in.open(path+"/prefix.map");
            size_t ple_at=0;
            require(bool(offsets_in>>ple.position>>ple.recent[0]>>ple.recent[1]>>ple_at) &&
                    ple.position>0 && ple_at && ple.recent[0]>=0 && ple.recent[0]<request.vocab &&
                    ple.recent[1]>=0 && ple.recent[1]<request.vocab,"invalid PLE prefix");
            ple.history=hc::tensor<char>(initial,ple_at,9*32768);
        }
        if(gdn && !text){
            projected.open(path+(pattern.front()=='S'?"/qsa.f32":"/gdn.f32"),std::ios::binary);
            feed.open(path+"/ffn.f32",std::ios::binary);
            feed_raw.open(path+"/ffn_raw.f32",std::ios::binary);
            require(projected && feed && feed_raw,"GDN output files");
        }
        if(moe && !text){
            moe_out.open(path+"/moe.f32",std::ios::binary);
            result.open(path+"/result.f32",std::ios::binary);
            require(moe_out && result,"expert output files");
        }
        Registry db;
        DecoderStreams streams;
        std::vector<Device> cards;
        std::vector<std::unique_ptr<hc::HybridBlock>> blocks;
        std::vector<sparse::Shape> shape(layers);
        uint64_t permanent=text?request.primary_bytes(2048)+(64ull<<20):0;
        hc::GdnChoice group;
        int recurrent=0;
        size_t states=0;
        for(int i=0;i<layers;++i){
            if(pattern[i]=='S'){
                std::ifstream config(path+"/stage-"+std::to_string(i)+".qsa");
                shape[i].parse(config);
                require(!text || shape[i].start==ple.position,"inconsistent prefix position");
                require(count<=size_t(shape[i].capacity-shape[i].start),"requested span exceeds QSA cache");
                // Size index work for this request. KV storage remains at the configured capacity.
                shape[i].horizon=shape[i].start+int(count);
                permanent+=shape[i].memory();
            }else{
                // The common HC stays on the owner under either schedule.
                // The planner reserves actual single or striped recurrent storage.
                permanent+=20ull<<20;
                ++recurrent;
            }
        }
        int owner=std::stoi(argv[2]);
        for(int i=0;i<layers;++i){
            const bool qsa=pattern[i]=='S';
            hc::Positions pos;
            const auto stem=path+"/stage-"+std::to_string(i);
            if(!i)for(int k=0;k<3;++k)pos.attn[k]=std::stoull(argv[3+k]);
            if(gdn){
                std::ifstream offsets(i?stem+".offsets":std::string(argv[12]));
                pos.parse(offsets,i!=0,qsa);
            }
            std::unique_ptr<FileBank> bank;
            if(moe){
                const std::string descriptor=i?stem+".map":std::string(argv[14]);
                bank=std::make_unique<FileBank>(argv[1],descriptor.c_str());
                if(!i){
                    cards=hc::select_cards(bank->spec(),owner,std::stoi(argv[15]),std::stoi(argv[16]),
                                           layers,permanent,request.vocab,recurrent,group,int(count+ple.position));
                    owner=cards.front().id;
                    if(text)db=dense::panel_registry(cards);
                    plan<<"expert_cards "<<cards.size()<<"\n";
                    group.dump(plan);
                }
            }
            std::vector<char> start;
            constexpr size_t bytes=hc::Recurrent::StateBytes;
            if(restored && !qsa){
                if(text){
                    size_t first=0,second=0;
                    require(bool(offsets_in>>first>>second) && first && second,"missing GDN checkpoint");
                    constexpr size_t h=offsetof(hc::Recurrent::Memory,state);
                    start=hc::tensor<char>(initial,first,h);
                    start.resize(bytes);
                    initial.seekg(second);
                    require(bool(initial.read(start.data()+h,bytes-h)),"truncated GDN state");
                }else start=hc::tensor<char>(initial,states++*bytes,bytes);
            }
            auto block=std::make_unique<hc::HybridBlock>(streams,db,file,pos,owner,cards,bank.get(),eps,
                     residual,!i && publish,gdn && !qsa,start.empty()?nullptr:start.data(),i?blocks.back()->result():nullptr,
                     qsa?&shape[i]:nullptr,group,link,
                     link && i && i!=ple.layer ? blocks.back()->ffn.get():nullptr,
                     link && i+1<layers && i+1!=ple.layer);
            if(i)require(block->lane().stream==blocks.back()->lane().stream,"disjoint owner streams");
            block->dump(plan);
            if(link)plan<<"hc_links "<<(int(block->attn->continuation())+int(block->ffn->continuation()))<<"\n";
            blocks.push_back(std::move(block));
        }
        if(text){
            hc::generate_hybrid(argv[1],path,pattern,request,ple,file,plan,blocks,cards,db);
            require(bool(plan),"execution plan");
            return 0;
        }
        auto &first=*blocks.front();
        const auto &lane=first.lane();
        auto &op=*first.attn;
        lane.select();
        for(size_t j=0;j<count;j++){
            auto x=hc::tensor<float>(input,j*32768,8192);
            check(cudaMemcpyAsync(op.residual(),x.data(),32768,cudaMemcpyHostToDevice,lane.stream));
            for(auto &stage:blocks)stage->step();
            std::vector<float> v;
            if(residual && !gdn){
                v=hc::tensor<float>(branch,j*8192,2048);
                check(cudaMemcpyAsync(op.branch_result(),v.data(),8192,cudaMemcpyHostToDevice,lane.stream));
                op.complete();
            }
            lane.select();check(cudaStreamSynchronize(lane.stream));
            if(std::getenv("P60_SPARSE_TRACE")){
                for(int i=0;i<layers;++i)if(blocks[i]->attention)
                    blocks[i]->attention->trace(path+"/qsa-"+std::to_string(i)+"-"+std::to_string(j)+".");
            }
            write_output(out,op.activation(),2048);
            write_output(raw,op.raw(),4);
            if(residual)write_output(next,op.result(),8192);
            if(gdn){
                write_output(projected,op.branch_result(),2048);
                write_output(feed,first.ffn->activation(),2048);
                write_output(feed_raw,first.ffn->raw(),4);
                if(moe){
                    write_output(moe_out,first.expert->y(),2048);
                    write_output(result,blocks.back()->result(),8192);
                }
            }
            if(publish){
                std::vector<half> page(2048);
                check(cudaMemcpy(page.data(),op.packed_activation(),4096,cudaMemcpyDeviceToHost));
                require(!std::memcmp(op.host_page(),page.data(),4096),"HC CPU relay differs from local activation");
            }
        }
        if(gdn){
            std::ofstream state(path+"/state.f32",std::ios::binary);
            std::vector<char> last(hc::Recurrent::StateBytes);
            for(int i=0;i<layers;++i){
                auto &stage=blocks[i];
                if(stage->attention){
                    std::ofstream delta(path+"/stage-"+std::to_string(i)+".append",std::ios::binary);
                    stage->attention->export_rows(delta);
                    continue;
                }
                if(stage->four)stage->four->export_state(last.data(),last.size());
                else stage->core->export_state(last.data(),last.size());
                require(bool(state.write(last.data(),last.size())),"state output");
            }
        }
        std::cout<<"hc_window rows="<<count<<" layers="<<layers<<" residual="<<residual<<" published="<<publish<<"\n";
    }catch(const std::exception &e){std::cerr<<e.what()<<"\n";return 1;}
}
