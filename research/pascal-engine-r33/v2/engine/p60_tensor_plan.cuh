#pragma once
#include "p60_safetensors.cuh"
#include "p60_branch_plan.cuh"
#include "p60_input_plan.hpp"
#include "p60_prefix_strategy.cuh"
#include "p60_graph_program.cuh"
#include "p60_attention_plan.cuh"
#include "p60_relay_calibration.cuh"
#include "p60_readout.cuh"
#include "p60_relay_rows.cuh"
#include "p60_moe_plan.cuh"
#include <numeric>
#include <chrono>
namespace p60 { namespace tensor {
using Range=RowRange;
struct Shard {
    Device device;
    attention::HistoryPolicy history{};
    relay::FoldPlan fold{};
    attention::WindowOwnership local_window;
    WorkspaceLayout<17> decode;
    WorkspaceLayout<10> prefix;
    Range expert,channel,group,word;
    moe::Reduction down{};
    moe::PrefixProjection projection{};
    uint64_t weights=0,cache=0,work=0;
    double compute=0,relay=0,front_time=0;
    uint64_t bytes()const{return weights+cache+work;}
    void price(const Shape &s,bool main,bool sliced,int prompt,int devices,const attention::HistoryPolicy &policy,relay::FoldPlan collective,int panel_rows,const attention::WindowOwnership &window_plan){
        const uint64_t h=s.H,i=channel.size,e=expert.size,g=group.size;
        const auto layout=s.mixer(0);
        const uint64_t q=layout.query_row(int(g)),k=layout.kv_row(int(g)),o=q+2*k;
        const uint64_t heads=q/s.D;
        local_window=window_plan;
        weights=2*h*word.size+window_plan.parameters;
        if(main)weights+=2*h*s.vocab+4*h;
        const auto feed=FeedSpec::routed(s.mlp(),WeightEncoding::MXFP4);
        const auto matrices=e?feed.bank_bytes(int(i),int(e)):0;
        weights+=s.layers*(matrices+e*(8*i+((main || !sliced)?4*h:0))+2*h*(o+q)+4*(o+heads));
        if(main || collective.local)weights+=s.layers*(4*h*3+2*h*s.E+4*s.E);
        if(g)for(int j=0;j<s.layers;j++)cache+=s.mixer(j).partition(int(g)).history().bytes();
        history=policy;fold=collective;
        const auto *flag=std::getenv("P60_TENSOR_MERGE_DOWN");
        down=moe::Reduction::choose(s.mlp(),sliced?moe::Result::ChannelSum:moe::Result::ExpertSum,
                                    flag && std::strcmp(flag,"1")==0);
        // On each card, the history merge is done before routed
        // projections start. Vocabulary voting follows the last feed.
        // All three run on the same per-device decoder stream.
        decode.pack({4*h+sizeof(Rank)*s.K,4*q,4*o,history.parts.bytes(heads,s.D),
                     g?2ull*s.D:0,4ull*s.K*i,4ull*down.rows,4*h,language::Readout::scores(word.size),
                     language::Readout::workspace(word.size),
                     main?4*h:0,main?4ull*s.E:0,(main || fold.local)?sizeof(Slot)*s.E:0,main?4ull*prompt:0,
                     main?4ull*(devices+1):0,main?4u:0,main?4u:0},{{2,5},{3,6},{6,8},{5,9}});
        work=decode.bytes;
        // The transient loader and prompt tile never coexist. Charge only
        // the larger allocation, in addition to the resident KV and weights.
        const uint64_t batch=std::min(prompt-1,panel_rows);
        uint64_t window=*std::max_element(s.windows.begin(),s.windows.end());
        const uint64_t upload=main?fold.staging(devices,4*batch*h):0;
        const uint64_t owned=collective.local?(batch+devices-1)/devices:0;
        const char *fuse=std::getenv("P60_TENSOR_GATE_EPILOGUE");
        const char *adjacent=std::getenv("P60_TENSOR_LOCAL_PAIRS");
        projection=moe::PrefixProjection::lower(s.mlp(),batch && fuse && std::strcmp(fuse,"1")==0,
                                               batch && adjacent && std::strcmp(adjacent,"1")==0);
        if(batch)prefix.pack({batch*(h*4+sizeof(Rank)*s.K),4*batch*std::max(projection.temporary(s.K,i),o),
                4*batch*std::max(s.K*i,q),4*batch*s.K*h,4*batch*h,moe::PromptExperts::order_bytes(batch,s.K,e),
                window && k?4*(batch+window-1)*k:0,4*(main?batch:owned)*h,
                4*(collective.local?owned:main?batch:0)*s.E,upload});
        work+=std::max<uint64_t>(prefix.bytes+window_plan.replicas(),p60::weights::Uploader::temporary_bytes);
        const double card=std::max(1.,device.bytes_us);
        const double per=double(s.K)*e/s.E;
        double active=per;
        if(!sliced)active+=std::sqrt(per*(1.-double(e)/s.E)*(s.E-s.K)/(s.E-1));
        // The FP32 gate and down recurrence do not saturate HBM.
        // On SM60, four active 2880 x 352 x 3 matrices took about
        // 61 us including the two launches. Use a 55% prior only for
        // this precision family on Pascal GP100.
        const double efficiency=device.cc==60 && feed.matrix.activation==Act::ShiftedGLU?.55:1.;
        compute=active*(e?double(matrices)/e:0.)/(card*efficiency);
    }
};
struct Assignment {
    std::vector<Shard> cut;
    std::vector<Slot> slots;
    double cost=INFINITY,objective=INFINITY,prefix_link_us=0;
    int decode_budget=0;
    double prefix_ranks=0;
    double prefix_attention_us=0,prefix_expert_us=0,overlap_us=0;
    PrefixStrategy staging;
    int front=0;
    struct Bid {
        int devices=0,front=0;
        double decode=0,prefix=0,total=INFINITY;
        int rows=0;double overlap=0;int local=0,full=0;
        uint64_t kv_temporary=0;
    };
    std::vector<Bid> bids;
    std::vector<std::pair<int,int>> attempts;
};
inline Assignment choose(const Shape &s,int prompt,int limit,int lo,int hi,const std::vector<int> &fixed,
                         int requested_front,bool sliced){
    int count;check(cudaGetDeviceCount(&count));
    require(count>0 && lo>0 && lo<=hi && requested_front>=0 && (!requested_front || s.G%requested_front==0),"device range or attention split");
    std::vector<Device> pool;
    const auto mlp=s.mlp();
    for(int j=0;j<(fixed.empty()?count:int(fixed.size()));++j){
        int id=fixed.empty()?j:fixed.at(j);
        require(id>=0 && id<count,"GPU ordinal");
        pool.push_back(query({id,0,0,0,11000,3.0}));
    }
    auto setting=[](const char *key,int fallback=0){
        auto p=std::getenv(key);return p?std::atoi(p):fallback;
    };
    const attention::HistoryPolicy::Options hints{setting("P60_TENSOR_GQA_COHORT"),
        setting("P60_TENSOR_WINDOW_COHORT",-1),setting("P60_TENSOR_HISTORY_ROWS",1),
        setting("P60_TENSOR_HISTORY_UPDATE"),setting("P60_TENSOR_HISTORY_PARTS"),
        setting("P60_TENSOR_WINDOW_PARTS"),setting("P60_TENSOR_TREE_SINKS")!=0,
        setting("P60_TENSOR_HISTORY_AUTO")!=0,setting("P60_TENSOR_MERGE_LANES")!=0};
    const int rolling=*std::max_element(s.windows.begin(),s.windows.end());
    const bool local=setting("P60_TENSOR_TOKEN_STRIPES")!=0;
    const bool auto_return=setting("P60_TENSOR_FOLD_AUTO")!=0;
    const bool copy=setting("P60_TENSOR_PREFILL_COPY")!=0;
    const int team=setting("P60_TENSOR_GATHER"),batch=setting("P60_TENSOR_PREFILL_BLOCK");
    const PrefixOptions options(batch,pool);
    const auto links=placement::relay_paths(pool,mlp);
    placement::Topology search(pool,links);
    Assignment best{};
    moe::RankTiles ranks(s.E,s.K,32);
    const int windows=setting("P60_TENSOR_WINDOW_OWNERS");
    const int full_owner=setting("P60_TENSOR_FULL_OWNERS");
    // Average visibility over this request's own output budget. A
    // saturated rolling history never pays for the full reservation.
    double history=0;
    for(int layer=0;layer<s.layers;++layer){
        const auto kv=s.mixer(layer).history();
        history+=double(kv.dense_pairs(prompt+limit-1)-kv.dense_pairs(prompt-1))/limit;
    }
    history/=s.layers;
    const double dense=2.*s.H*(2*s.head_width()+2*s.kv_width());
    const double kv_read=4.*history*s.kv_width();
    const int prefix_rows=InputPlan::partition(prompt,batch,true).batched;
    double attention_ops=0;
    if(prefix_rows){
        // FP32 accumulation. One multiply and add for each coefficient
        // of QKV+output projections, then both QK and value contractions.
        attention_ops=dense*prefix_rows*s.layers;
        for(int l=0;l<s.layers;++l)
            attention_ops+=4.*s.head_width()*s.mixer(l).history().dense_pairs(prefix_rows);
    }
    if(fixed.empty())search.cache.open(pool,lo,hi);
    auto solve=[&](){
        for(int n=lo;n<=std::min(hi,int(pool.size()));n++){
            if(search.cache.active() && n!=int(search.cache.selected.size()))continue;
            int checked=0;
            for(int attention=1;attention<=n && attention<=s.G;attention*=2){
            if(search.cache.active() && search.cache.front!=attention)continue;
            if(s.G%attention || (requested_front && requested_front!=attention))continue;
            if(local && !relay::FoldPlan::can_own_rows(prompt,batch,n,attention,s.H,s.K))continue;
            Assignment::Bid bid;
            auto score=[&](std::vector<Device> cards){
                const auto &owner=cards.front();
                if(fixed.empty())std::stable_sort(cards.begin()+1,cards.end(),[&](const Device &a,const Device &b){
                    const auto cost=[&](const Device &p){
                        return p.host_median?p.host_median+.25*(p.host_p90-p.host_median):
                            8.+4.*(p.numa!=owner.numa);
                    };
                    return cost(a)<cost(b);
                });
                const auto history_policy=attention::HistoryPolicy::compile(hints,s.capacity,prompt,
                    rolling,s.D,s.mixer(0).sharing(),s.G/attention,
                    std::all_of(cards.begin(),cards.begin()+attention,[](const Device &d){return d.cc==60;}));
                auto fold=relay::FoldPlan::choose(prompt,batch,n,attention,s.H,s.K,
                        std::all_of(cards.begin(),cards.end(),[](const Device &d){return d.cc==60;}),
                        auto_return,copy,team,local,setting("P60_TENSOR_RETAIN_STRIPE")!=0,setting("P60_TENSOR_KEEP_INPUT")!=0,
                        setting("P60_TENSOR_DUPLEX_RETURNS")!=0);
                auto price=[&](const PrefixStrategy &panel){
                    Placement banks;
                    if(!sliced){
                        auto limited=cards;
                        for(int j=0;j<n;++j){
                            Shard x{};x.device=limited[j];x.word=Range::split(s.vocab,j,n);
                            if(j<attention)x.group=Range::split(s.G,j,attention);
                            x.price(s,j==0,sliced,prompt,n,history_policy,fold,panel.rows,panel.local);
                            if(x.bytes()>=limited[j].remaining())return;
                            limited[j].state+=x.bytes();
                        }
                        placement::per_layer_capacity(limited,s.layers);
                        try{
                            banks=distribute(limited,owner.id,s.H,s.I,s.E,s.K,0,sizeof(Rank),true,true);
                        }catch(const std::runtime_error&){return;}
                        if(int(banks.banks.size())!=n)return;
                    }
                    std::vector<Shard> plan;
                    // A directed calibration times the whole transfer including
                    // its events and kernels. Contention adds payload bytes on the
                    // same root, not another complete software round trip.
                    auto service=[&](int j,int count){
                        if(!j)return 0.;
                        const auto &d=cards[j];
                        int peers=0;
                        if(d.root>=0)for(int i=1;i<count;++i)if(i!=j && cards[i].root==d.root)++peers;
                        const double wire=d.root_bytes_us>0?d.root_bytes_us:d.host_bytes_us;
                        const auto round_trip=d.host_reference?d.host_median+.25*(d.host_p90-d.host_median)
                                          :8.+4.*(d.numa!=owner.numa);
                        return round_trip+peers*4.*s.H/wire;
                    };
                    for(int j=0;j<n;j++){
                        auto d=cards[j];
                        Shard x{};
                        x.device=d;
                        x.word=Range::split(s.vocab,j,n);
                        x.group=j<attention?Range::split(s.G,j,attention):Range{};
                        x.expert=sliced?Range{0,s.E}:Range{banks.banks[j].begin,banks.banks[j].count};
                        x.channel=sliced?Range::split(s.I,j,n,32):Range{0,s.I};
                        x.price(s,j==0,sliced,prompt,n,history_policy,fold,panel.rows,panel.local);
                        if(x.bytes()>d.remaining())return;
                        plan.push_back(x);
                        plan.back().relay=service(j,n);
                        if(j<attention)plan.back().front_time=(dense+kv_read)/attention/d.bytes_us+service(j,attention);
                    }
                    auto finish=[&](const char *kind,int peers,auto work){
                        return placement::Fanout::finish(kind,peers,owner.launch_us,work);
                    };
                    const double compute=finish("moe",n,[&](int j){return plan[j].compute+plan[j].relay;});
                    const double attention_us=finish("front",attention,[&](int j){return plan[j].front_time;});
                    const double head=finish("head",n,[&](int j){
                        return 2.*s.H*plan[j].word.size/cards[j].bytes_us+plan[j].relay;
                    });
                    const double rx=owner.link_bytes_us>0.?owner.link_bytes_us:owner.host_bytes_us;
                    const double cost=s.layers*(compute+attention_us+4.*s.H*(n+attention-2)/rx)+head;
                    ++checked;
                    // At automatic tiled placement the same solver has both
                    // local and central return paths. Price the actual input,
                    // never reserved KV capacity. The budget is an upper bound
                    // on future decode steps, not an observed completion length.
                    double links_us=0,front_wire=0,expert_wire=0;
                    if(prefix_rows){
                        const size_t row=sizeof(float)*size_t(s.H);
                        const double front=fold.row_transfer_us(cards,attention,row,0);
                        const double back=fold.row_transfer_us(cards,n,row,s.K*sizeof(Rank));
                        front_wire=double(prefix_rows)*s.layers*front;
                        if(panel.local.live()){
                            const double path=relay::FoldPlan::phase_us(cards,attention,1.,1.);
                            front_wire-=panel.local.transfer_us(prefix_rows,front,path);
                        }
                        expert_wire=double(prefix_rows)*s.layers*back;
                        links_us=front_wire+expert_wire;
                    }
                    // A small attention group can avoid the whole reduction,
                    // yet concentrate nearly all prompt work on one device.
                    // Price each barrier-separated stage by its slowest shard.
                    // With whole banks, use the expected active fraction. With
                    // channels, every GPU covers all banks at the actual width.
                    const auto projected=ranks.prompt(prefix_rows,panel.rows,
                             fold.duplex && fold.keep && panel.slices);
                    double front_us=0,expert_us=0;
                    if(prefix_rows)for(const auto &x:plan){
                        // FP32 throughput for the 128x32 FP16-weight, F32-input
                        // panel. The measured N series uses about half of peak
                        // on SM60 (1024 inputs, K=2880). This is a cost estimate.
                        const double rate=std::max(1.,x.device.fp32_ops_us*(x.device.cc==60?.50:1.));
                        front_us=std::max(front_us,attention_ops*(double(x.group.size)/s.G)/rate);
                        const double active=projected*x.expert.size/s.E;
                        // Each output tile issues even when the channel tail is
                        // partial. Only routed matrices pay this rounding cost.
                        const double up_rows=128.*((2*x.channel.size+127)/128);
                        const double down_rows=128.*((s.H+127)/128);
                        const double ops=2.*(s.H*up_rows+down_rows*x.channel.size)*active*s.layers;
                        expert_us=std::max(expert_us,ops/rate);
                    }
                    double overlap=0.;
                    if(fold.duplex && panel.experts)
                        overlap+=panel.overlap_us(expert_wire,expert_us,prefix_rows);
                    if(fold.duplex && panel.early){
                        const double full=double(std::count(s.windows.begin(),s.windows.end(),0))/s.layers;
                        // Output-only splitting hides part of just one direction
                        // on full layers. A streamed mixer also receives in waves.
                        // The local-owner mixer has its own upload barrier.
                        // Only ordinary, distributed panels use this pipeline.
                        const int ordinary=s.layers-panel.local.full_layers-panel.local.windows;
                        const double fraction=panel.mixers?1.:.5*full;
                        const double exposed=prefix_rows*double(ordinary)*fold.row_transfer_us(
                                  cards,attention,sizeof(float)*size_t(s.H),0);
                        overlap+=fraction*panel.overlap_us(exposed,front_us,prefix_rows);
                    }
                    const double prefill=links_us+front_us+expert_us-overlap;
                    const double objective=cost*limit+prefill;
                    if(objective<bid.total)bid={n,attention,cost,prefill,objective,panel.rows,overlap,panel.local.participants,panel.local.full_layers,panel.local.replicas()};
                    if(objective>=best.objective)return;
                    best.staging=panel;best.overlap_us=overlap;best.prefix_ranks=projected;
                    best.objective=objective;best.prefix_link_us=links_us;best.decode_budget=limit;
                    best.prefix_attention_us=front_us;best.prefix_expert_us=expert_us;
                    best.cost=cost;best.front=attention;best.cut=std::move(plan);
                    best.slots=banks.address;
                    if(sliced)for(int id=0;id<s.E;++id)best.slots.push_back({owner.id,id,0});
                };
                auto panel=options.bind(prompt,s.G/attention,history_policy.full!=0,s.K,cards,fold);
                // Each alternative obtains an independent workspace and
                // bank allocation. Never require the additional resident
                // window projections when the ordinary plan fits.
                const bool eligible=fold.local && fold.duplex && attention==n;
                const auto window=p60::attention::WindowOwnership::choose(
                    s,n,prefix_rows,panel.rows,eligible && (windows>0 || (windows<0 && panel.selected)));
                if(full_owner<=0){
                    if(windows<=0 || !window.live())price(panel);
                    if(window.live()){panel.local=window;price(panel);}
                }
                // Explicit full ownership is a required plan. In automatic
                // mode weigh it alongside the smaller entry, independently
                // checking every shard's peak during the same request.
                if(full_owner>0 || (full_owner<0 && panel.selected)){
                    panel.local=p60::attention::WindowOwnership::choose(
                        s,n,prefix_rows,panel.rows,eligible,true);
                    if(panel.local.full_layers)price(panel);
                }
            };
            search.enumerate(pool,n,0,!fixed.empty(),score);
            if(bid.devices)best.bids.push_back(bid);
            }
            best.attempts.push_back({n,checked});
        }
    };
    solve();
    if(search.cache.active() && best.cut.empty()){
        search.cache.selected.clear();
        best.attempts.clear();best.bids.clear();
        solve();
    }
    require(!best.cut.empty(),"no fully resident placement for the requested topology");
    std::vector<Device> ordered;
    for(const auto &shard:best.cut)ordered.push_back(shard.device);
    search.cache.save(pool,ordered,best.front);
    return best;
}

}} // p60::tensor
