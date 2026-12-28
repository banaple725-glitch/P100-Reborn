#pragma once
#include "p60_runtime.cuh"
#include "p60_host_paths.cuh"
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <string>
#include <vector>
namespace p60 {
// Only active for an explicit profiling request. Each interval is entirely
// on one device and stream. Worker clocks start AFTER the ready wait.
// Owner "ready" spans include parallel work and are never added to it.
class StageTrace {
    struct Interval {
        const int device;
        const std::string kind;
        const int width;
        cudaEvent_t a=nullptr,b=nullptr;
        std::vector<float> us;
        Interval(int d,const char *label,int n):device(d),kind(label),width(n){
            check(cudaEventCreate(&a));
            try{check(cudaEventCreate(&b));}catch(...){cudaEventDestroy(a);throw;}
        }
        ~Interval(){cudaSetDevice(device);cudaEventDestroy(a);cudaEventDestroy(b);}
        void read(){
            float elapsed=0;
            check(cudaEventSynchronize(b));
            check(cudaEventElapsedTime(&elapsed,a,b));
            us.push_back(elapsed*1000.f);
        }
    };
    std::vector<std::unique_ptr<Interval>> times;
    std::map<int,std::vector<Interval*>> per_device;
    size_t cursor=0,frames=0;
    bool active=false;
    const size_t stride;
public:
    explicit StageTrace(size_t every=32):stride(every){require(stride>0,"zero profiling stride");}
    struct Mark {
        cudaEvent_t end;
        cudaStream_t stream;
        void close()const{if(end)check(cudaEventRecord(end,stream));}
    };
    void start(size_t step){active=(step%stride==0);cursor=0;}
    Mark open(const Lane &l,const char *label,int width){
        if(!active)return {};
        if(cursor==times.size()){
            require(!frames,"variable stage count");
            times.emplace_back(std::make_unique<Interval>(l.device,label,width));
            per_device[l.device].push_back(times.back().get());
        }
        auto &q=*times[cursor++];
        require(l.device==q.device && q.kind==label && q.width==width,"stage changed during profiling");
        check(cudaEventRecord(q.a,l.stream));
        return {q.b,l.stream};
    }
    // Read only at an existing text/output boundary. At this point the
    // graph's own completion signal may precede the diagnostic end event.
    void collect(const Lane &owner){
        if(!active)return;
        require(cursor==times.size(),"missing stage times");
        for(auto &group:per_device){
            check(cudaSetDevice(group.first));
            for(auto *i:group.second)i->read();
        }
        owner.select();++frames;
        active=false;
    }
    void dump(const std::string &path,int owner,int horizon,std::ostream &plan,const char *file="stage-time.tsv")const{
        using Key=std::tuple<std::string,int,int>;
        std::map<Key,std::vector<float>> groups;
        for(const auto &t:times){
            auto &v=groups[Key(t->kind,t->device,t->width)];
            // Initial frame allocates events. Exclude that frame from all
            // estimates, including intervals not affected by allocation.
            if(t->us.size()>1)v.insert(v.end(),t->us.begin()+1,t->us.end());
        }
        std::ofstream out(path+"/"+file);
        out<<"p60-hybrid-stage-v1 "<<placement::bus_name(owner)<<" "<<horizon<<'\n'<<std::setprecision(9);
        for(auto &entry:groups){
            auto &v=entry.second;
            if(v.empty())continue;
            std::sort(v.begin(),v.end());
            const auto &k=entry.first;
            const auto &kind=std::get<0>(k);
            const int width=std::get<2>(k);
            const double median=(v[(v.size()-1)/2]+v[v.size()/2])*.5;
            const double p90=v[(9*v.size()-1)/10];
            out<<kind<<' '<<placement::bus_name(std::get<1>(k))<<' '<<width<<' '<<v.size()<<' '<<median<<' '<<p90<<'\n';
            plan<<"stage_time kind="<<kind<<" width="<<width<<" n="<<v.size()<<" median_us="<<median<<" p90_us="<<p90<<'\n';
        }
        out.close();require(bool(out),"writing stage profile");
        plan<<"stage_profile frames="<<(frames?frames-1:0)<<" stride="<<stride<<"\n";
    }
};
} // p60