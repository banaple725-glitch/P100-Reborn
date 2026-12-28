#pragma once
#include "p60_gdn_four.cuh"
#include "p60_sparse_layer.cuh"
#include "p60_file.cuh"
#include "p60_relay_calibration.cuh"
#include "p60_gdn_cost.cuh"
#include "p60_panel_cost.cuh"
#include <memory>

namespace p60 {namespace hc {
struct Positions {
    size_t attn[3]{},gdn[7]{},ffn[3]{},qsa[10]{};
    void parse(std::istream &f,bool front,bool attention){
        auto next=[&](size_t &v){require(bool(f>>v),"incomplete layer offsets");};
        if(front)for(auto &x:attn)next(x);
        if(attention){for(auto &x:qsa)next(x);}
        else for(auto &x:gdn)next(x);
        for(auto &x:ffn)next(x);
    }
};
template<class T>std::vector<T> tensor(std::ifstream &in,size_t pos,size_t n){
    std::vector<T> v(n);in.seekg(pos);
    require(bool(in.read(reinterpret_cast<char*>(v.data()),n*sizeof(T))),"truncated layer tensor");
    return v;
}
struct GdnChoice {
    std::vector<Device> members,panels;
    std::vector<placement::Budget> alternatives;
    int samples=0;
    double stage_price[6]{};
    bool split()const{return members.size()==4;}
    void dump(std::ostream &s)const{
        s<<"gdn_sections "<<(split()?4:1)<<"\n";
        s<<"gdn_profiled_cards "<<samples<<"\n";
        if(stage_price[0]){
            s<<"stage_price";
            for(auto v:stage_price)s<<" "<<v;
            s<<"\n";
        }
        s<<"qsa_panels "<<panels.size()<<"\n";
        for(const auto &b:alternatives)s<<"panel_cost "<<b.count<<" "<<b.front_cards<<" "<<b.front_us<<"\n";
        for(const auto &b:alternatives)s<<"hybrid_cost "<<b.count<<" "<<b.placements<<" "
            <<b.stage_count<<" "<<b.expert_us<<" "<<b.head_us<<" "<<b.stage_us<<"\n";
    }
};
inline std::vector<Device> select_cards(const LayerSpec &m,int owner,int count,int limit,int layers,
                                       uint64_t state,int vocab,int recurrent,GdnChoice &gdn,int horizon){
    const bool allow=recurrent>0 && !std::getenv("P60_SINGLE_GDN");
    int total=0;check(cudaGetDeviceCount(&total));
    require(count>0 && count<=total && owner>=0 && owner<total && layers>0,"invalid device range");
    std::vector<Device> cards;
    if(limit){
        for(int i=0;i<total;++i){
            cudaDeviceProp p;check(cudaGetDeviceProperties(&p,i));
            if(p.major==6 && p.minor==0)cards.push_back(query({i,768ull<<20,0,0,10000.,2.}));
        }
        auto links=placement::relay_paths(cards,m);
        const char *file=std::getenv("P60_STAGE_TIMES");
        placement::StagePrice price(cards,links,file,horizon);
        GdnBudget budget(cards,links,recurrent,allow,std::getenv("P60_GDN_TIMES"),&price);
        const char *setting=std::getenv("P60_QSA_PANELS");
        const int max_panels=setting?std::stoi(setting):0;
        require(max_panels>=0 && max_panels<=4,"invalid QSA device bound");
        const int sparse=layers-recurrent;
        dense::PanelBudget fronts(max_panels,sparse,horizon,&price);
        if(file){budget.calibration(gdn.stage_price);fronts.calibration(gdn.stage_price+3);}
        // Shape::memory initially counts all rows locally. The callback
        // places the same bytes exactly once before laying out the experts.
        if(max_panels){
            require(state>=sparse*dense::PanelBudget::matrix,"explicit QSA state");
            state-=sparse*dense::PanelBudget::matrix;
        }
        auto groups=[&](const std::vector<Device> &trial,const placement::PriceGroup &commit){
            budget(trial,[&](const std::vector<Device> &v,const placement::StageGroup &x){
                fronts(v,x,commit);
            });
        };
        auto pick=placement::choose_count(m,cards,count,limit,ReturnPolicy::RankedView,links,state,layers,vocab,
                 [=](int n)->uint64_t{return vocab?(uint64_t(vocab+n-1)/n)*(2*m.hidden+4)+(1u<<20):0;},
                 std::cref(groups));
        gdn.samples=int(budget.measured());
        gdn.alternatives=std::move(pick.costs);
        for(int j:pick.plan.extra.panels)gdn.panels.push_back(pick.plan.chosen.at(j));
        for(int j:pick.plan.extra.members)gdn.members.push_back(pick.plan.chosen.at(j));
        require(!pick.plan.chosen.empty(),"no full HC placement");
        return std::move(pick.plan.chosen);
    }
    const uint64_t head=vocab?(uint64_t(vocab+count-1)/count)*(2*m.hidden+4)+(1u<<20):0;
    const bool four=allow && count>=4;
    if(!four)state+=recurrent*(76ull<<20);
    for(int j=0;j<count;++j){
        const uint64_t stripe=four && j<4?recurrent*(18ull<<20):0;
        cards.push_back(query({(owner+j)%total,768ull<<20,(j?0ull:state)+head+stripe,0,10000.,2.}));
        if(four && j<4)gdn.members.push_back(cards.back());
    }
    placement::per_layer_capacity(cards,layers);
    return cards;
}
// The first block owns the uploaded FP32 residual. Later blocks refer to
// the previous output until the decode span is destroyed. A stream pool
// keeps the whole owner path ordered without a device-to-device copy.
struct HybridBlock {
    const Positions positions;
    std::unique_ptr<Lane> single;
    std::unique_ptr<ExpertExecutor> expert;
    std::unique_ptr<Window> attn,ffn;
    std::unique_ptr<Recurrent> core;
    std::unique_ptr<FourWay> four;
    std::unique_ptr<sparse::Layer> attention;
    const Lane &lane()const{return expert?expert->origin_lane():*single;}
    float *result()const{return expert?ffn->result():attn->result();}
    HybridBlock(DecoderStreams &streams,const Registry &db,std::ifstream &file,const Positions &pos,
                   int owner,const std::vector<Device> &cards,FileBank *bank,float eps,bool residual,
                   bool publish,bool gdn,const void *state,float *bound,const sparse::Shape *sa,const GdnChoice &group,
                   bool link=false,const Window *prior=nullptr,bool defer=false):positions(pos){
        const bool sections=group.split();
        if(bank){
            const auto &m=bank->spec();
            require((gdn || sa) && m.hidden==2048 && m.native_branches && cards.front().id==owner,"invalid HC expert placement");
            expert=std::make_unique<ExpertExecutor>(m,owner,cards,bank->view(),db,true,ReturnPolicy::RankedView,nullptr,&streams);
            expert->connect_banks();
        }else single=std::make_unique<Lane>(owner,&streams);
        const Lane &l=lane();
        l.select();
        auto window=[&](const size_t *p,bool cpu,bool post,float *x,float *target,const float *response,const Window *from,bool next){
            auto gamma=tensor<float>(file,p[0],8192);
            auto down=tensor<half>(file,p[1],260*8192);
            auto up=tensor<half>(file,p[2],8192*256);
            return std::make_unique<Window>(l,Weights{gamma.data(),down.data(),up.data(),eps},db,cpu,post,x,target,response,false,from,next,
                (from && from==attn.get() && four && std::getenv("P60_PANEL_RECEIVE"))?&four->p:nullptr);
        };
        attn=window(pos.attn,publish || (gdn && sections) || (sa && !group.panels.empty()),residual,bound,nullptr,nullptr,prior,link);
        if(sa){
            attention=std::make_unique<sparse::Layer>(l,*attn,*sa,pos.qsa,eps,file,db,streams,group.panels);
        }else if(gdn){
        auto mat=std::make_unique<Recurrent::Model>();
        auto load=[&](int i,void *to,size_t bytes){
            file.seekg(pos.gdn[i]);
            require(bool(file.read(reinterpret_cast<char*>(to),bytes)),"truncated recurrent tensor");
        };
        load(0,mat->matrix,12288*2048*sizeof(half));
        load(1,mat->matrix+12288*2048,64*2048*sizeof(half));
        load(2,mat->conv,sizeof(mat->conv));
        load(3,mat->bias,sizeof(mat->bias));
        load(4,mat->alpha,sizeof(mat->alpha));
        load(5,mat->scale,sizeof(mat->scale));
        auto projection=tensor<half>(file,pos.gdn[6],2048*4096);
        if(sections)four=std::make_unique<FourWay>(streams,l,*attn,*mat,projection.data(),eps,db,state,group.members);
        else core=std::make_unique<Recurrent>(l,*attn,*mat,projection.data(),eps,db,state);
        }else return;
        ffn=window(pos.ffn,false,bank!=nullptr,attn->result(),expert?expert->x():nullptr,expert?expert->y():nullptr,link?attn.get():nullptr,defer);
    }
    Graph enter,leave;
    size_t captured=0,launches=0,parts=0;
    bool has_input=false,local_gdn=false,local_expert=false;
    Graph prefix_enter;
    template<class Retain>void capture_enter(Graph &graph,Retain retain,dense::Fp32Projection *math,sparse::TilePrompt *tile=nullptr){
        graph.record(lane(),[&](cudaStream_t q){
            if(four && !ffn->receives())retain(four->encode_join(q));
            if(attention)retain(attention->encode_output(q,tile));
            retain(attn->encode(q,false));
            retain(ffn->encode(q,true));
            retain(expert->encode_boundary(q,true,math));
            if(std::getenv("P60_EDGE_EXPERT")){
                const int count=expert->encode_local(q);
                retain(count);local_expert=count>0;
            }
        });
    }
    void specialize_entry(StepPlan::Versions &versions,dense::Fp32Projection &math,sparse::TilePrompt *tile){
        require(!local_expert && enter.exec,"prompt route requires separate expert graphs");
        capture_enter(prefix_enter,[](int){},&math,tile);
        require(prefix_enter.exec && versions.emplace(enter.exec,&prefix_enter).second,
                "prompt route graph capture");
    }
    void connect(HybridBlock *after){
        require(expert && ffn && (core || four || attention),"incomplete HC step");
        const Lane &l=lane();
        if(after)require(l.device==after->lane().device && l.stream==after->lane().stream,
                         "HC transition must remain on one stream");
        auto retain=[&](int count){if(count){captured+=count;++parts;}};
        capture_enter(enter,retain,nullptr);
        leave.record(l,[&](cudaStream_t q){
            retain(expert->encode_boundary(q,false));
            retain(ffn->encode(q,false));
            if(after){
                retain(after->attn->encode(q,true));
                if(after->four && std::getenv("P60_EDGE_GDN")){
                    const int count=after->four->encode_local(q);
                    retain(count);after->local_gdn=count>0;
                }
            }
        });
        require(enter.exec && leave.exec,"failed to bind HC owner path");
        if(after)after->has_input=true;
    }
    // Recurrences keep their coupled writer. Detached KV writes have their own cursor epilogue.
    void write_history(Submit q){
        if(!has_input)attn->prepare(q);
        if(four)four->project(nullptr,local_gdn,q);
        else if(core)core->step(q);
        else attention->history_step(q);
    }
    void joined_step(StageTrace *clock,Submit q={}){
        const auto &l=lane();
        if(!has_input)attn->prepare(q);
        if(four)four->project(clock,local_gdn,q);
        else if(core)core->step(q);
        else attention->project(clock,q);
        q.select(l);
        q.launch(l,enter);
        expert->run_branches(local_expert,q);
        q.launch(l,leave);
        q.count(launches,2);
    }
    void step(StageTrace *clock=nullptr,Submit q={}){
        if(enter.exec){joined_step(clock,q);return;}
        attn->prepare(q);
        if(four)four->step(clock,q);
        else if(core)core->step(q);
        else if(attention)attention->step(clock,q);
        else return;
        attn->complete(q);
        ffn->prepare(q);
        if(expert){expert->step(q);ffn->complete(q);}
    }
    void dump(std::ostream &plan)const{
        attn->program().dump(plan);
        if(attn->pair_expand())plan<<"pair_expand attention\n";
        if(ffn && ffn->pair_expand())plan<<"pair_expand ffn\n";
        if(four){
            plan<<"gdn_columns "<<four->columns()<<"\n"<<"state_vector_bytes "<<four->vector_bytes()<<"\n";
            four->p.dump(plan);
        }
        if(core)core->p.dump(plan);
        if(attention){
            attention->program().dump(plan);
            plan<<"index_sector "<<(attention->packed_index()?64:0)<<"\n";
            plan<<"rank_grid "<<attention->rank_grid()<<"\n";
        }
        if(ffn)ffn->program().dump(plan);
        if(expert)expert->program().dump(plan);
    }
};
}}
