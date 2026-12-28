#pragma once
#include "p60_executor.cuh"
namespace p60 {namespace text {
// Balance entire rows against a measured, directed host round trip.
// Calibration is a planning estimate only. Kernels still bind the exact
// selected device, row count, layout, arithmetic and binary independently.
struct RowCost {
    double serial=0,chosen=0;
    int samples=0,reused=0;
    struct Distribution {
        std::vector<int> ids,rows;
        double us=std::numeric_limits<double>::infinity();
    };
    Distribution assign(const Device &owner,const std::vector<Device>&peers,
                        const Registry &db,int h,int n,int limit,const std::string *planning_domain=nullptr,Registry::PanelCache *cache=nullptr){
        std::vector<Device> cards{owner};
        cards.insert(cards.end(),peers.begin(),peers.end());
        const int size=int(cards.size());
        std::vector<double> rate(size),latency(size);
        std::map<int,std::vector<double>> efficiencies;
        for(int j=0;j<size;++j){
            const Device &d=cards[j];
            Key key;key.cc=d.cc;key.columns=key.ld=h;key.rows=n;key.align=16;key.binding_device=d.id;
            rate[j]=db.panel_rate(key,n,&samples,&reused,std::getenv("P60_JOINT_FRONT")!=nullptr,planning_domain,cache);
            if(rate[j]>0 && d.bytes_us>0)efficiencies[d.cc].push_back(rate[j]*(2.*h)/d.bytes_us);
        }
        for(auto &kv:efficiencies)std::sort(kv.second.begin(),kv.second.end());
        for(int j=0;j<size;++j){
            const Device &d=cards[j];
            auto &r=rate[j];
            if(!r){
                auto &e=efficiencies[d.cc];
                const double eff=e.empty()?1.:std::min(1.,.5*(e[e.size()/2]+e[(e.size()-1)/2]));
                r=d.bytes_us*eff/(2.*h);
            }
            if(j){
                const double bandwidth=std::min(d.host_bytes_us,owner.host_bytes_us);
                if(!(bandwidth>0)){rate[j]=0;continue;}
                // Only one directed transfer is charged per worker. The
                // reference already includes both ends and event handoff.
                latency[j]=d.host_reference?
                    std::max(4.*h/bandwidth,d.host_median+(4.*h-d.host_reference)/bandwidth):
                    4.*h/bandwidth+2.*d.launch_us;
                rate[j]=1./(1./r+4./bandwidth);
            }
        }
        Distribution best;
        serial=best.us=n/rate[0];best.ids={0};best.rows={n};
        for(int count=2;count<=limit;++count){
            // The owner waits for the furthest completion and then gathers
            // the whole CPU tail. Account for contention between siblings.
            std::vector<int> use{0};
            while(int(use.size())<count){
                double min_cost=std::numeric_limits<double>::infinity();
                int id=-1;
                for(int j=1;j<size;++j){
                    if(!rate[j] || std::find(use.begin(),use.end(),j)!=use.end())continue;
                    if(cards[j].remaining()<uint64_t(128)*(2*h+4)+4ull*h)continue;
                    int siblings=0;
                    for(int k:use)if(k && cards[k].root>=0 && cards[k].root==cards[j].root)++siblings;
                    const double cost=latency[j]+(double(n)/count)/rate[j]+
                      (4.*h+4.*n/count)*siblings/(2*cards[j].host_bytes_us);
                    if(cost<min_cost){min_cost=cost;id=j;}
                }
                if(id<0)break;
                use.push_back(id);
            }
            if(int(use.size())<count)break;
            std::vector<double> delay(size);
            for(int j:use)if(j){
                int siblings=0;
                for(int k:use)if(k && k!=j && cards[k].root>=0 && cards[k].root==cards[j].root)++siblings;
                delay[j]=latency[j]+(4.*h+4.*n/count)*siblings/(2*cards[j].host_bytes_us);
            }
            // Solve for the smallest common finish time with enough row
            // capacity. The owner's allocation already covers all rows.
            auto capacity=[&](int j,double t){
                const uint64_t room=j?(cards[j].remaining()-4ull*h)/(2*h+4):n;
                const int bound=int(std::min<uint64_t>(room,n))/4*4;
                return t<=delay[j]?0:std::min(bound,int(std::min(double(n),(t-delay[j])*rate[j]))/4*4);
            };
            double low=0,high=serial;
            for(int step=0;step<32;++step){
                const double mid=(low+high)*.5;
                int64_t total=0;
                for(int j:use)total+=capacity(j,mid);
                if(total<n)low=mid;else high=mid;
            }
            std::vector<int> cuts;
            int left=n;
            for(int j:use){
                int part=std::min(left,capacity(j,high));
                cuts.push_back(part);left-=part;
            }
            if(left || *std::min_element(cuts.begin(),cuts.end())<128)continue;
            double us=high+4.*(n-cuts[0])/owner.host_bytes_us+(count-1)*owner.launch_us;
            if(us<best.us)best={use,cuts,us};
        }
        chosen=best.us;
        for(auto &id:best.ids)--id; // peers indexing, owner becomes -1
        return best;
    }
};
}} // namespace p60::text