#pragma once
#include "p60_text_span.cuh"
#include "p60_host_paths.cuh"
#include "p60_tuning.cuh"

namespace p60 { namespace text {
// Evaluate the best expert placement for each count or every feasible
// owner and worker set. Price the actual stack shapes, multiplying
// their cost by the number of layer occurrences. Planning allocates no
// model buffers. RowTeam applies the same capacity rule when binding.
class SpanPrice {
    const LayerSpec &model;
    ReturnPolicy policy;
    Registry rates;
    std::map<int,int> jobs;
    void add(bool recurrent,const TextRecurrent &a,const TextAttention &b){
        int64_t n=recurrent?int64_t(a.channels())+a.width()+2ll*a.heads:
                            int64_t(b.query_extent())+2ll*b.dim*b.kv_heads;
        require(n>=1 && n<=INT_MAX,"stacked front row count");
        ++jobs[int(n)];
    }
public:
    SpanPrice(const LayerSpec &m,ReturnPolicy p,const TextSpan &span,bool gdn,
              const TextRecurrent &a,const TextAttention &b):model(m),policy(p){
        // Read each timing table once. The model and each physical device
        // are still checked against every candidate's own planning domain.
        if(auto *f=std::getenv("P60_REGISTRY"))rates.load(f);
        if(auto *f=std::getenv("P60_PANEL_TIMES"))rates.panel_history(f);
        add(gdn,a,b);
        for(auto &entry:span.stages)add(entry->recurrent,entry->gdn,entry->gqa);
    }
    Registry::PanelCache cache;
    void operator()(placement::Decision &candidate){
        const auto &cards=candidate.chosen;
        const int owner=cards.front().id;
        const auto layout=committed_layer(model,cards,owner,policy);
        auto name=domain(model,layout,cards,owner);
        if(std::getenv("P60_CUBIN_DIR")){
            const auto *sha=std::getenv("P60_CUBIN_SHA256");
            require(sha && std::strlen(sha)==64,"missing router identity for planning");
            int version=0;check(cudaDriverGetVersion(&version));
            name+=".drv"+std::to_string(version)+".image"+sha;
        }
        RowTeam team;
        team.reserve(cards,layout,owner,nullptr);
        const int per_front=std::stoi(std::getenv("P60_FRONT_CARDS"));
        for(const auto &job:jobs){
            const int rows=job.first;
            const int cap=rows%4 || model.hidden%4?1:std::min({int(team.devices.size())+1,per_front,rows/128});
            RowCost cost;
            const auto plan=cost.assign(cards.front(),team.devices,rates,model.hidden,rows,cap,&name,&cache);
            candidate.extra.front_us+=plan.us*job.second;
            candidate.extra.front_samples+=cost.samples;
            candidate.extra.front_slices+=int(plan.ids.size()-1)*job.second;
        }
    }
};
}} // p60::text