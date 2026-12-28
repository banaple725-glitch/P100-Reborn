#pragma once
#include "p60_calibrate.cuh"
#include "p60_linear.cuh"

namespace p60 { namespace dense {
// Reuse the graph's tensor bindings after the request has completed. The
// tuning pass is read-only on its inputs and never writes to a live result.
inline Registry panel_registry(const std::vector<Device>& cards){
    const auto *path=std::getenv("P60_PANEL_REGISTRY");
    if(!path)return Registry{};
    const auto *binary=std::getenv("P60_PANEL_IMAGE");
    require(binary && std::strlen(binary)==64,"missing panel executable hash");
    int drv=0;check(cudaDriverGetVersion(&drv));
    std::ostringstream id;
    id<<"dense."<<binary<<".drv"<<drv;
    for(auto &d:cards){
        cudaDeviceProp p{};
        check(cudaGetDeviceProperties(&p,d.id));
        id<<'.'<<d.id<<'.'<<p.major<<p.minor<<'.'<<p.multiProcessorCount<<'.'<<p.memoryBusWidth<<'.';
        constexpr char hex[]="0123456789abcdef";
        for(unsigned char b:p.uuid.bytes)id<<hex[b>>4]<<hex[b&15];
    }
    Registry db(id.str());
    db.load(path);
    return db;
}

struct PanelTrials {
    Registry &db;
    std::ostream &log;
    const bool tune=std::getenv("P60_TUNE_PANELS")!=nullptr;
    std::set<std::string> visited;
    int bound=0,reused=0,samples=0;
    void visit(const Program &p){
        for(const auto &op:p.ops){
            const auto &key=op.key;
            if(key.layout!=Layout::DensePanel || key.sum!=Sum::LegacyDenseF16)continue;
            ++bound;
            if(!visited.insert(key.identity()).second)continue;
            const bool hit=db.measured(key);
            if(hit)++reused;
            if(tune && !hit){
                auto x=Linear::bind(p,key,{op.input.at(0),op.input.at(1),op.output.at(0)});
                Lane q(op.device);
                Storage tmp;tmp.reserve(q.device,4ull*key.rows);
                x.y=tmp.get<float>();
                KernelTrials timer(db,key,q);
                auto kernels=Registry::variants(key,{Kernel::DenseFour,Kernel::DenseWarp,Kernel::DenseDuo,Kernel::DenseStripe},{128,256});
                auto issue=[&](Choice c){x.issue(c,q.stream);};
                for(auto c:kernels){
                    issue(c);
                    double us=timer.measure(c,32,issue);
                    log<<"panel_trial device="<<q.device<<" rows="<<key.rows<<" impl="<<int(c.impl)<<" us="<<us<<"\n";
                    ++samples;
                }
            }
            log<<"panel_choice device="<<op.device<<" rows="<<key.rows<<" cached="<<int(hit)
               <<" bound="<<int(op.chosen.impl)<<" next="<<int(db.bind(key).impl)<<"\n";
        }
    }
    void finish(const char *path,bool changed=false){
        if(samples || changed)db.save(path);
        log<<"panel_registry bindings="<<bound<<" unique="<<visited.size()<<" reused="<<reused<<" samples="<<samples<<"\n";
    }
};
}}
