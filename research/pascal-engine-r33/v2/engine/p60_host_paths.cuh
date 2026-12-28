#pragma once
#include "p60_executor.cuh"
#include "p60_placement_cache.cuh"
#include <map>
#include <functional>
#include <tuple>
namespace p60 { namespace placement {
inline std::string bus_name(int id){
    cudaDeviceProp p;check(cudaGetDeviceProperties(&p,id));
    char v[32];
    std::snprintf(v,sizeof(v),"%04x:%02x:%02x.0",p.pciDomainID,p.pciBusID,p.pciDeviceID);
    return v;
}
struct Transfer {
    uint64_t bytes;
    double median,p90,bytes_us;
};
class HostPaths {
    std::map<std::pair<std::string,std::string>,Transfer> matrix;
public:
    explicit HostPaths(const char *file){
        if(!file)return;
        std::ifstream f(file);
        std::string h;require(bool(f>>h) && h=="p60-host-paths-v1","CPU relay table schema");
        std::string a,b;
        Transfer t{};
        while(f>>a){
            require(bool(f>>b>>t.bytes>>t.median>>t.p90>>t.bytes_us),"truncated CPU relay table");
            require(a!=b && t.bytes && t.median>0. && t.p90>=t.median && t.bytes_us>0. &&
                    std::isfinite(t.median) && std::isfinite(t.p90) && std::isfinite(t.bytes_us),"CPU relay timing");
            require(matrix.emplace(std::make_pair(a,b),t).second,"ambiguous directed relay entry");
        }
        require(f.eof() && !matrix.empty(),"empty CPU relay profile");
    }
    bool bind(const std::string &origin,const std::string &name,Device &d)const{
        if(matrix.empty() || name==origin)return true;
        const auto it=matrix.find({origin,name});
        if(it==matrix.end())return false;
        const auto &a=it->second;
        d.host_reference=a.bytes;d.host_median=a.median;d.host_p90=a.p90;
        d.host_bytes_us=a.bytes_us;
        return true;
    }
};
// Reuse the same owner/directed-relay search for bank, channel and
// attention placements. Memory and algorithm scores belong to the
// operation being placed. A fixed card list is never reordered here.
class Topology {
    std::vector<std::string> buses;
    const HostPaths &links;
public:
    PlacementCache cache;
    Topology(const std::vector<Device> &pool,const HostPaths &table):links(table){
        std::set<int> ids;
        for(auto &d:pool){
            require(ids.insert(d.id).second,"duplicate topology member");
            buses.push_back(bus_name(d.id));
        }
    }
    template<class Offer>void enumerate(const std::vector<Device> &devices,int count,
                                        uint64_t owner_bytes,bool fixed,Offer offer)const{
        require(count>0 && size_t(count)<=devices.size() && devices.size()==buses.size() &&
                (!fixed || size_t(count)==devices.size()),"device combination");
        const size_t n=devices.size();
        std::vector<Device> chosen,workers;
        chosen.reserve(count);workers.reserve(n);
        if(!fixed && cache.active()){
            if(size_t(count)!=cache.selected.size())return;
            const auto first=cache.selected.front();
            for(int index:cache.selected){
                auto d=devices[index];
                if(!d.remaining() || !links.bind(buses[first],buses[index],d))return;
                chosen.push_back(d);
            }
            if(owner_bytes>chosen.front().remaining())return;
            chosen.front().state+=owner_bytes;
            offer(chosen);
            return;
        }
        for(size_t i=0;i<(fixed?1:n);++i){
            const auto &root=devices[i];
            if(!root.remaining() || owner_bytes>root.remaining())continue;
            chosen.assign(1,root);chosen[0].state+=owner_bytes;
            workers.clear();
            for(size_t j=0;j<n;++j)if(i!=j){
                auto d=devices[j];
                if(!d.remaining() || !links.bind(buses[i],buses[j],d))continue;
                workers.push_back(d);
            }
            auto visit=[&](auto &self,size_t start)->void{
                size_t need=size_t(count)-chosen.size();
                if(!need){offer(chosen);return;}
                for(size_t j=start;j+need<=workers.size();++j){
                    chosen.push_back(workers[j]);self(self,j+1);chosen.pop_back();
                }
            };
            visit(visit,0);
        }
    }
};
// A model can share a subset of its routed cards with other resident
// stages. Charge only the devices actually selected, before dividing
// remaining memory into layer budgets. us refers to the entire request step.
struct StageGroup {
    double us=0;
    std::vector<int> members;
    double front_us=0;
    std::vector<int> panels;
    int front_samples=0,front_slices=0;
};
using PriceGroup=std::function<void(const std::vector<Device>&,const StageGroup&)>;
using AssignGroups=std::function<void(const std::vector<Device>&,const PriceGroup&)>;
struct Decision {
    StageGroup extra;
    std::vector<Device> chosen;
    int considered=0,front_evaluated=0;
    double objective=std::numeric_limits<double>::infinity();
    double worst=std::numeric_limits<double>::infinity(),sum=std::numeric_limits<double>::infinity();
};
// Call at binding time, before allocating model weights. Only complete,
// legal sets with exactly budget active expert banks can be chosen.
// Neither the score nor the assignment depends on a token or a weight.
// Homogeneous expert geometry across the span. Account for every layer's
// weights, temporary storage, reply buffers and maps, after reserving the
// sum of all attention and recurrent storage on the common origin.
inline void per_layer_capacity(std::vector<Device> &cards,size_t copies){
    require(copies>0,"empty layer budget");
    if(copies==1)return;
    for(auto &card:cards){
        uint64_t room=card.remaining();
        card.reserved+=room-room/copies;
    }
}
using PlacementPrice=std::function<void(Decision&)>;
inline double head_cost(const LayerSpec &m,const std::vector<Device> &set,int vocab){
    double cost=0;
    const int n=int(set.size());
    for(int i=0;i<n && vocab;++i){
        const int rows=int(int64_t(vocab)*(i+1)/n-int64_t(vocab)*i/n);
        cost=std::max(cost,double(rows)*m.hidden*2/set[i].bytes_us);
    }
    return cost;
}
inline Decision for_count(const LayerSpec &model,const std::vector<Device> &devices,int budget,
                       ReturnPolicy policy,const HostPaths &links,uint64_t owner_state=0,size_t copies=1,
                       const AssignGroups &groups={},const PlacementPrice &joint={},int vocab=0,const Topology *search=nullptr){
    model.validate();
    require(budget>0 && budget<=model.route.experts && size_t(budget)<=devices.size(),"device budget");
    Decision best;
    std::unique_ptr<Topology> owned;
    if(!search){
        owned=std::make_unique<Topology>(devices,links);search=owned.get();
    }
    search->enumerate(devices,budget,owner_state,false,[&](const std::vector<Device> &chosen){
        const auto &owner=chosen.front();
        auto score=[&](const std::vector<Device> &reserved,const StageGroup &extra){
            LayoutPlan layout;
            auto limited=reserved;
            per_layer_capacity(limited,copies);
            try{layout=plan_layer(model,limited,owner.id,policy);}
            catch(const std::runtime_error&){return;}
            catch(const std::invalid_argument&){return;}
            if(layout.placement.banks.size()!=size_t(budget))return;
            ++best.considered;
            double worst=0,total=0;
            for(size_t j=0;j<chosen.size();j++){
                const auto &d=chosen[j];
                const auto &b=layout.placement.banks[j];
                require(b.device==d.id,"bank order");
                // Include spread of the measured transfer as a planning cost.
                // No cross-device clock subtraction or reinterpretation as a kernel time.
                double us=b.estimated_us+d.host_p90-d.host_median;
                if(!layout.ranked && !j && model.shared_width)us+=double(model.bank_bytes(model.shared_width))/d.bytes_us;
                worst=std::max(worst,us);total+=us;
            }
            double objective=worst*copies+extra.us+extra.front_us;
            StageGroup actual=extra;
            if(joint){
                // The nonnegative panel budget cannot rescue a placement
                // whose other components already exceed the best full bid.
                objective+=head_cost(model,limited,vocab);
                if(objective>best.objective)return;
                Decision priced;
                priced.chosen=limited;priced.extra=extra;
                joint(priced);
                ++best.front_evaluated;
                objective+=priced.extra.front_us-extra.front_us;
                actual=std::move(priced.extra);
            }
            if(std::tie(objective,total)<std::tie(best.objective,best.sum)){
                best.worst=worst;best.sum=total;best.chosen=limited;
                best.extra=std::move(actual);best.objective=objective;
            }
        };
        if(groups)groups(chosen,score);
        else score(chosen,{});
    });
    return best;
}
inline Decision choose(const LayerSpec &model,const std::vector<Device> &devices,int budget,
                       ReturnPolicy policy,const HostPaths &links,uint64_t owner_state=0,size_t copies=1){
    auto best=for_count(model,devices,budget,policy,links,owner_state,copies);
    require(!best.chosen.empty(),"no full placement within CPU topology, memory and arithmetic limits");
    return best;
}
struct Budget {
    int count,placements;
    double expert_us,head_us;
    double stage_us=0;
    int stage_count=0;
    double front_us=0;
    int front_cards=0;
    int front_samples=0,front_slices=0,front_evaluated=0;
};
struct CountChoice {
    Decision plan;
    std::vector<Budget> costs;
};
// The word head and expert banks share the same card set. Its memory and
// slowest shard depend on the requested count. Score a count by a model of
// resident MoE traffic plus vocabulary reads, not a full decode prediction.
template<class Reserve>
inline CountChoice choose_count(const LayerSpec &model,const std::vector<Device>& cards,
                 int low,int high,ReturnPolicy policy,const HostPaths &links,
                 uint64_t owner_state,size_t copies,int vocab,Reserve shard_bytes,const AssignGroups &groups={},
                 const PlacementPrice &postprice={},bool all_placements=false){
    require(low>0 && low<=high && vocab>=0,"invalid card-count interval");
    const int cap=std::min({int(cards.size()),high,model.route.experts,vocab?vocab:high});
    CountChoice answer;
    Topology search(cards,links);
    search.cache.open(cards,low,cap);
    auto solve=[&](){
        double best=std::numeric_limits<double>::infinity();
        for(int n=low;n<=cap;++n){
            if(search.cache.active() && n!=int(search.cache.selected.size()))continue;
            auto subset=cards;
            for(auto &d:subset)d.state+=shard_bytes(n);
            auto candidate=for_count(model,subset,n,policy,links,owner_state,copies,groups,
                                     all_placements?postprice:PlacementPrice{},vocab,&search);
            if(!candidate.considered){
                answer.costs.push_back({n,0,0,0});
                continue;
            }
            if(postprice && !all_placements)postprice(candidate);
            const double head=head_cost(model,candidate.chosen,vocab);
            const double expert=candidate.worst*copies;
            answer.costs.push_back({n,candidate.considered,expert,head,candidate.extra.us,int(candidate.extra.members.size()),
                                     candidate.extra.front_us,int(candidate.extra.panels.size()),
                                     candidate.extra.front_samples,candidate.extra.front_slices,candidate.front_evaluated});
            const double score=expert+head+candidate.extra.us+candidate.extra.front_us;
            if(score<best){
                best=score;
                answer.plan=std::move(candidate);
            }
        }
    };
    solve();
    if(search.cache.active() && answer.plan.chosen.empty()){
        search.cache.selected.clear();
        answer.costs.clear();
        solve();
    }
    require(!answer.plan.chosen.empty(),"no full placement in the requested device range");
    search.cache.save(cards,answer.plan.chosen);
    return answer;
}
}} // namespace p60::placement
