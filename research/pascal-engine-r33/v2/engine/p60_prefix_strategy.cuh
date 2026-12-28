#pragma once
#include "p60_prompt_window.cuh"
#include "p60_relay_rows.cuh"
#include <numeric>
#include "p60_window_ownership.hpp"
namespace p60 {
// Physical staging decisions for known input positions. This plan is bound
// before sizing any shard. No generator position or vocabulary step can enter
// a wave. A caller-supplied panel width always takes precedence.
struct PrefixStrategy {
    int rows=0;
    bool reuse=false,early=false,mixers=false,slices=false,experts=false;
    bool selected=false;
    int wave=0;
    bool compact=false;
    attention::WindowOwnership local;
    void dump(std::ostream &s)const{
        s<<"prefix_strategy vector_panel="<<int(std::getenv("P60_TENSOR_VECTOR_PANEL") && std::atoi(std::getenv("P60_TENSOR_VECTOR_PANEL")))<<" rows="<<rows<<" automatic="<<selected<<" wave="<<wave
         <<" reuse="<<reuse<<" early="<<early<<" mixers="<<mixers<<" slices="<<slices
         <<" vector_kv="<<int(reuse && !compact && attention::vector_workspace())<<" experts="<<experts<<" compact="<<compact<<" window_owners="<<local.participants
         <<" window_layers="<<local.windows<<" local_rows="<<local.rows
         <<" halo_host_bytes="<<local.host_bytes()<<" window_weights="<<local.parameters
         <<" full_layers="<<local.full_layers<<" full_positions="<<(local.full_layers?local.positions:0)
         <<" full_host_bytes="<<local.full_host()<<" full_workspace_bytes="<<local.replicas()
         <<" full_resident_bytes="<<local.resident_history()<<"\n";
    }
    // Only the smaller of transfer and compute is hideable. In a pair of
    // alternating halves one half is exposed. Round down to complete panels.
    double overlap_us(double bytes_us,double compute_us,int count)const{
        if(!rows || !bytes_us || count<rows)return 0.;
        return .5*std::min(bytes_us,compute_us)*double((count/rows)*rows)/count;
    }
};
struct PrefixOptions {
    PrefixStrategy requested;
    bool automatic=false;
    // Each entry is the number of rows a single K/V group can keep
    // resident. Values come from this executable and the installed GPUs.
    std::map<int,std::array<int,2>> measured;
    PrefixOptions(int rows,const std::vector<Device> &pool){
        auto on=[](const char *name){const char *v=std::getenv(name);return v && std::atoi(v)!=0;};
        requested={rows,on("P60_TENSOR_REUSE_KV_TILE"),on("P60_TENSOR_OVERLAP_PREFIX"),
                   on("P60_TENSOR_STREAM_MIXERS"),on("P60_TENSOR_SLICE_INPUT"),
                   on("P60_TENSOR_STREAM_EXPERTS")};
        requested.compact=on("P60_TENSOR_COMPACT_KV_TILE");
        automatic=on("P60_TENSOR_AUTO_PANEL");
        if(automatic)for(auto &d:pool)if(d.cc==60){
            auto &v=measured[d.id];
            v[0]=attention::wave_rows(d.id,1,false,true);
            v[1]=attention::wave_rows(d.id,1,true,true);
        }
    }
    PrefixStrategy bind(int count,int groups,bool paired,int ranks,
                        const std::vector<Device> &cards,const relay::FoldPlan &fold)const{
        auto plan=requested;
        if(!automatic || !plan.rows || !fold.duplex || !fold.retain || !fold.keep ||
                !fold.local || groups<1 || ranks<2)return plan;
        int common=0;
        for(const auto &d:cards){
            const auto it=measured.find(d.id);
            if(it==measured.end())return plan;
            const int wave=4*(it->second[paired]/(4*groups));
            if(!wave || (common && common!=wave))return plan;
            common=wave;
        }
        if(common<=0)return plan;
        const int unit=std::lcm(32,common);
        const int target=std::max(plan.rows,2*common);
        const int aligned=unit*((target+unit-1)/unit);
        if(aligned>4096 || count-1<aligned)return plan;
        // Require a disjoint scratch suffix for the simultaneous return.
        const int workers=int(cards.size()),partial=((aligned+63)/64)*32*ranks;
        const int inbox=((aligned+workers-1)/workers)*workers;
        plan.rows=aligned;plan.wave=common;
        plan.reuse=plan.early=plan.selected=true;
        // The row-owner path consumes a complete full-history wave or
        // an aligned sliding chunk. Both stay inside the causal panel.
        plan.mixers=aligned>=512 && aligned>=2*common;
        plan.experts=plan.slices=partial+inbox<=ranks*aligned && aligned>=512;
        return plan;
    }
};
} // p60
