#pragma once
#include "p60_runtime.cuh"
namespace p60 {
// Candidate enumeration, eligibility and timing have one implementation.
// The execution path supplies its own active operands and original checks.
// Never hold a CUDA event or consult a registry in the steady-state loop.
struct KernelTrials {
    Registry &db;
    const Key &key;
    const Lane &lane;
    cudaEvent_t start=nullptr,stop=nullptr;
    KernelTrials(Registry &registry,const Key &k,const Lane &queue):db(registry),key(k),lane(queue){
        require(k.binding_device<0 || k.binding_device==lane.device,"calibration lane mismatch");
        lane.select();
        check(cudaEventCreate(&start));
        try{check(cudaEventCreate(&stop));}catch(...){cudaEventDestroy(start);throw;}
    }
    KernelTrials(const KernelTrials&)=delete;
    ~KernelTrials(){cudaEventDestroy(stop);cudaEventDestroy(start);}
    template<class Issue>double measure(Choice c,int repeats,Issue launch){
        check(cudaEventRecord(start,lane.stream));
        for(int j=0;j<repeats;j++)launch(c);
        check(cudaEventRecord(stop,lane.stream));
        check(cudaEventSynchronize(stop));
        float ms=0;check(cudaEventElapsedTime(&ms,start,stop));
        double us=1000.*ms/repeats;
        db.add(key,c,us);
        return us;
    }
};
} // namespace p60
