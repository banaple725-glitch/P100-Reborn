#pragma once
#include "p60_issue_assist.hpp"
#include <cuda_runtime.h>
#include <memory>
#include <vector>
namespace p60 { namespace backend {
// Host-side asynchronous submission only. Each worker retains one device
// context across layers. Its stream, graph and both events still belong
// to the caller. No worker computes a token, waits for the GPU or reads
// a returned CPU page.
class DeviceIssuers {
    struct Slot {
        const int ordinal;
        bool selected=false,active=false;
        cudaStream_t stream=nullptr;
        cudaGraphExec_t graph=nullptr;
        cudaEvent_t before=nullptr,after=nullptr;
        cudaError_t result=cudaSuccess;
        IssueAssist helper;
        explicit Slot(int d):ordinal(d){}
        void operator()(){
            result=selected?cudaSuccess:cudaSetDevice(ordinal);
            if(result!=cudaSuccess)return;
            selected=true;
            result=cudaStreamWaitEvent(stream,before,0);
            if(result==cudaSuccess)result=cudaGraphLaunch(graph,stream);
            if(result==cudaSuccess && after)result=cudaEventRecord(after,stream);
        }
    };
    std::vector<std::unique_ptr<Slot>> slots;
    std::vector<Slot *> batch;
public:
    void issue(int d,cudaStream_t stream,cudaGraphExec_t graph,cudaEvent_t ready,cudaEvent_t done){
        if(d<0 || !stream || !graph || !ready)throw std::invalid_argument("unbound device issuer");
        if(size_t(d)>=slots.size())slots.resize(size_t(d)+1);
        if(!slots[d])slots[d]=std::make_unique<Slot>(d);
        auto &s=*slots[d];
        if(s.active)throw std::logic_error("repeated device in one fork");
        s.stream=stream;s.graph=graph;s.before=ready;s.after=done;
        batch.push_back(&s);s.active=true;
        s.helper.start(s);
    }
    cudaError_t drain(){
        auto rc=cudaSuccess;
        for(auto *s:batch){
            s->helper.join();
            s->active=false;
            if(rc==cudaSuccess)rc=s->result;
        }
        batch.clear();
        return rc;
    }
    static DeviceIssuers &current(){
        static thread_local DeviceIssuers x;
        return x;
    }
};
}} // p60::backend
