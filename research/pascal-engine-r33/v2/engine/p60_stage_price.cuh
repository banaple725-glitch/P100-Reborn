#pragma once
#include "p60_host_paths.cuh"
#include <algorithm>
#include <map>
#include <fstream>

namespace p60 {namespace placement {
// A profile describes one resident group. Never compare one profiled
// group's measured time to another group's peak. Normalize the observed
// durations against the SAME analytic model applied to all proposals.
class StagePrice {
    std::map<std::string,Device> by_bus;
    std::map<std::string,std::map<int,double>> spans;
    int panel_count=0;
    Device origin{};
public:
    StagePrice(const std::vector<Device> &devices,const HostPaths &links,const char *file,int horizon){
        if(!file)return;
        std::ifstream f(file);
        std::string version,root;
        int length=0;
        require(bool(f>>version>>root>>length) && version=="p60-hybrid-stage-v1" &&
                length==horizon,"stage calibration horizon");
        for(auto d:devices){
            const auto bus=bus_name(d.id);
            if(d.cc==60 && links.bind(root,bus,d))by_bus.emplace(bus,d);
        }
        require(by_bus.count(root),"stage profile origin not in current topology");
        origin=by_bus.at(root);
        std::string name,bus;
        int n=0,count=0;
        double median=0,p90=0;
        while(f>>name){
            require(bool(f>>bus>>n>>count>>median>>p90) && n>=1 && n<=4 && count>0 &&
                    std::isfinite(median) && std::isfinite(p90) && median>0 && p90>=median &&
                    by_bus.count(bus),"invalid timed stage");
            const bool panel=name=="panel" || name=="index" || name=="qsa_ready";
            const bool remote=name=="panel" || name=="gdn_remote";
            require((panel || name=="gdn_local" || name=="gdn_ready" || name=="gdn_remote") &&
                    remote==(bus!=root),"invalid stage origin");
            if(panel && !panel_count)panel_count=n;
            require(n==(panel?panel_count:4) && spans[name].emplace(by_bus.at(bus).id,median).second,
                    "ambiguous stage width");
        }
        require(f.eof() && !spans.empty(),"missing stage times");
        if(panel_count)require(spans.at("index").size()==1 && spans.at("qsa_ready").size()==1 &&
              int(spans.at("panel").size())==panel_count,"incomplete panel timings");
        if(spans.count("gdn_remote") || spans.count("gdn_local") || spans.count("gdn_ready"))
            require(spans.at("gdn_local").size()==1 && spans.at("gdn_ready").size()==1 &&
                    spans.at("gdn_remote").size()==3,"incomplete recurrent timings");
    }
    bool four()const{return spans.count("gdn_ready");}
    int width()const{return panel_count;}
    const Device &main()const{return origin;}
    double self(const char *key)const{return spans.at(key).at(origin.id);}
    std::vector<Device> workers(const char *key)const{
        std::vector<Device> group;
        // Restore the original device ordinals, without exporting them.
        for(const auto &row:by_bus)if(spans.at(key).count(row.second.id))group.push_back(row.second);
        return group;
    }
    double branch(const char *key,int id)const{return spans.at(key).at(id);}
    double slack(const char *ready,const char *local,const char *remote)const{
        double longest=self(local);
        for(const auto &x:spans.at(remote))longest=std::max(longest,x.second);
        return std::max(0.,self(ready)-longest);
    }
    static double middle(std::vector<double> sample){
        std::sort(sample.begin(),sample.end());
        return (sample[(sample.size()-1)/2]+sample[sample.size()/2])*.5;
    }
};
}} // p60::placement