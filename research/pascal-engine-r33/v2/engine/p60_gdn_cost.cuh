#pragma once
#include "p60_stage_price.cuh"
#include "p60_host_paths.cuh"
#include "p60_gdn_four.cuh"
namespace p60 { namespace hc {
// Memory and bandwidth of one complete GDN layer. HC and QSA buffers
// are accounted for on the owner separately, before any layer is loaded.
class GdnBudget {
    using Solo=fast::FieldMemory<16>;
    using Part=fast::FieldMemory<4>;
    static constexpr uint64_t full=sizeof(Solo)+sizeof(fast::FieldWeights<16>)+2048ull*4096*2+8192;
    static constexpr uint64_t shard=sizeof(Part)+sizeof(fast::FieldWeights<4>)+2048ull*1024*2+8192;
    static constexpr uint64_t reply=2048*sizeof(float2);
    static constexpr uint64_t input=2048*sizeof(half);
    struct Rate {double primary,worker;};
    std::map<int,Rate> times;
    std::map<std::pair<int,int>,double> transfer;
    double own_scale=1,remote_scale=1,issue=0;
    int layers;
    bool permit_four;
    static double bridge(const Device &d,double bytes){
        // Extrapolate only the payload correction from a measured relay.
        return placement::bridge_price(bytes,d.host_bytes_us,d.host_reference,d.host_median,d.host_p90);
    }
    static double cost(const Device &d,int width){
        constexpr double bytes=12352.*2048*2+2048.*4096*2+524288.*8;
        return (bytes/width)/d.bytes_us;
    }
public:
    GdnBudget(const std::vector<Device> &cards,const placement::HostPaths &links,int count,bool allow,
              const char *file,const placement::StagePrice *profile=nullptr):layers(count),permit_four(allow){
        std::map<std::string,Rate> raw;
        if(file){
            std::ifstream f(file);
            std::string key,dev;
            require(bool(f>>key) && key=="p60-gdn-sm60-16x128-v1","invalid GDN profile");
            Rate v{};
            while(f>>dev){
                require(bool(f>>v.primary>>v.worker) && std::isfinite(v.primary) && std::isfinite(v.worker) &&
                        v.primary>0 && v.worker>0 && raw.emplace(dev,v).second,"invalid GDN device calibration");
            }
            require(f.eof() && !raw.empty(),"missing GDN timings");
        }
        std::map<int,std::string> names;
        for(const auto &d:cards){
            const auto &key=names[d.id]=placement::bus_name(d.id);
            auto t=raw.find(key);
            if(t!=raw.end() && d.cc==60)times[d.id]=t->second;
        }
        // Do not compare a measured card with peaks on an uncovered card.
        if(times.size()!=cards.size())times.clear();
        for(const auto &a:cards)for(auto b:cards)if(a.id!=b.id){
            if(!links.bind(names.at(a.id),names.at(b.id),b))continue;
            // A link record times a complete round trip including the
            // return page. Do not charge another round trip for that page.
            transfer[{a.id,b.id}]=bridge(b,input+reply);
        }
        if(profile && profile->four() && permit_four){
            const auto &p=*profile;
            const auto &main=p.main();
            auto chosen=p.workers("gdn_remote");
            std::vector<double> ratios;
            own_scale=p.self("gdn_local")/(times.empty()?cost(main,4):times.at(main.id).primary);
            for(const auto &w:chosen){
                int concurrent=w.root>=0 && main.root==w.root;
                for(const auto &x:chosen)if(w.root>=0 && x.id!=w.id && w.root==x.root)++concurrent;
                const double share=(reply+input)*concurrent/(2*w.host_bytes_us);
                const double body=times.empty()?cost(w,4):times.at(w.id).worker;
                ratios.push_back(p.branch("gdn_remote",w.id)/(transfer.at({main.id,w.id})+share+body));
            }
            remote_scale=p.middle(ratios);
            issue=p.slack("gdn_ready","gdn_local","gdn_remote");
        }
    }
    void calibration(double *a)const{a[0]=own_scale;a[1]=remote_scale;a[2]=issue;}
    size_t measured()const{return times.size();}
    void operator()(const std::vector<Device> &v,const placement::PriceGroup &test)const{
        if(!layers){test(v,{});return;}
        const Device &d=v.front();
        if(d.remaining()>=full*layers){
            auto group=v;
            group[0].state+=full*layers;
            const double t=times.empty()?cost(d,1):4*times.at(d.id).primary;
            test(group,{layers*t,{0}});
        }
        if(!permit_four || v.size()<4 || d.remaining()<(shard+reply)*layers)return;
        int n=int(v.size());
        for(int a=1;a<n-2;++a)for(int b=a+1;b<n-1;++b)for(int c=b+1;c<n;++c){
            double longest=own_scale*(times.empty()?cost(d,4):times.at(d.id).primary);
            bool fits=true;
            std::array<placement::BranchPrice,3> order;
            int at=0;
            for(int j:{a,b,c}){
                const auto &w=v[j];
                auto e=transfer.find({d.id,w.id});
                if(w.cc!=60 || e==transfer.end() || w.remaining()<shard*layers){fits=false;break;}
                int concurrent=0;
                if(w.root>=0)for(int k:{0,a,b,c})if(k!=j && w.root==v[k].root)++concurrent;
                const double body=times.empty()?cost(w,4):times.at(w.id).worker;
                const double us=placement::branch_price(body,e->second,reply+input,w.host_bytes_us,concurrent);
                order[at++]={j,us};
                longest=std::max(longest,remote_scale*us);
            }
            if(!fits)continue;
            auto group=v;
            group[0].state+=(shard+reply)*layers;
            for(int k:{a,b,c})group[k].state+=shard*layers;
            if(placement::prioritize("front"))placement::longest_first(order);
            test(group,{layers*std::max(longest+issue,3.*reply/d.host_bytes_us),{0,order[0].id,order[1].id,order[2].id}});
        }
    }
};
}} // p60::hc