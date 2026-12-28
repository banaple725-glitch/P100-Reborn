#pragma once
#include "p60_stage_price.cuh"
#include "p60_packed_rows.cuh"
#include "p60_host_paths.cuh"
namespace p60 { namespace dense {
// Reserve the Q/V/K planes before charging expert banks. An overlapping
// front and the owner index are two arms, priced by the slower one.
// Scalar estimates are planning inputs, never runtime measurements.
class PanelBudget {
    int cap,layers;
    size_t scoring_bytes;
    double index_scale=1,panel_scale=1,issue=0;
    static double worker(const Device &d,int n,int common){
        const double payload=width*2.+(rows/n)*4.;
        const double transfer=std::max(payload/d.host_bytes_us,
             d.host_median+(payload-double(d.host_reference))/d.host_bytes_us);
        return double(matrix/n)/d.bytes_us+transfer+d.host_p90-d.host_median+
                             common*payload/(2*d.host_bytes_us);
    }
public:
    static constexpr int width=2048,rows=9216;
    static constexpr uint64_t matrix=uint64_t(width)*rows*2;
    PanelBudget(int maximum,int count,size_t horizon,const placement::StagePrice *profile=nullptr):cap(maximum),layers(count),
        scoring_bytes(640*4096+(horizon/4)*256){
        if(!profile || !profile->width() || !cap)return;
        const auto &p=*profile;
        const auto chosen=p.workers("panel");
        std::vector<double> ratios;
        index_scale=p.self("index")*p.main().bytes_us/double(scoring_bytes);
        for(auto &w:chosen){
            int common=w.root>=0 && p.main().root==w.root;
            for(auto &d:chosen)if(w.id!=d.id && w.root>=0 && d.root==w.root)++common;
            ratios.push_back(p.branch("panel",w.id)/worker(w,p.width(),common));
        }
        panel_scale=p.middle(ratios);
        issue=p.slack("qsa_ready","index","panel");
    }
    void calibration(double *a)const{a[0]=index_scale;a[1]=panel_scale;a[2]=issue;}
    void operator()(const std::vector<Device> &v,const placement::StageGroup &stage,
                    const placement::PriceGroup &offer)const{
        if(!cap || !layers){offer(v,stage);return;}
        const auto &main=v.front();
        const double index=index_scale*double(scoring_bytes)/main.bytes_us;
        if(main.remaining()>=matrix*layers){
            auto local=v;local[0].state+=matrix*layers;
            auto q=stage;q.front_us=layers*(matrix/main.bytes_us+index);
            offer(local,q);
        }
        for(int n=1;n<=cap && n<int(v.size());++n){
            const int part=rows/n;
            const uint64_t need=PackedRows::bytes(part)*layers;
            // Match the actual page and each direction of the measured
            // full CPU relay. Include shared host-root serialization.
            auto q=stage;
            std::vector<Device> group=v;
            double longest=0;
            for(int k=0;k<n;++k){
                int best=0;double best_time=std::numeric_limits<double>::infinity();
                for(int j=1;j<int(v.size());++j){
                    auto &d=v[j];
                    if(d.cc!=60 || d.remaining()<need ||
                       std::find(q.panels.begin(),q.panels.end(),j)!=q.panels.end())continue;
                    int common=d.root!=-1 && d.root==main.root;
                    for(auto id:q.panels)common+=d.root!=-1 && d.root==v[id].root;
                    const double t=panel_scale*worker(d,n,common);
                    if(t<best_time){best=j;best_time=t;}
                }
                if(!best)break;
                q.panels.push_back(best);
                group[best].state+=need;
                longest=std::max(longest,best_time);
            }
            if(int(q.panels.size())!=n)continue;
            const double gather=double(rows*4)/main.host_bytes_us;
            if(panel_scale!=1.){
                // A later member on the same root also affects earlier members.
                for(auto id:q.panels){
                    const auto &d=v[id];
                    int common=d.root>=0 && d.root==main.root;
                    for(auto other:q.panels)if(other!=id && d.root>=0 && d.root==v[other].root)++common;
                    longest=std::max(longest,panel_scale*worker(d,n,common));
                }
            }
            q.front_us=layers*(std::max(longest,index)+issue+gather);
            offer(group,q);
        }
    }
};
}}
