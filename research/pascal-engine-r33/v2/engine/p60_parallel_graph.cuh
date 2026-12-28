#pragma once
#include "p60_schedule.cuh"
#include "p60_linear_graph.cuh"
#include "p60_runtime.cuh"
namespace p60 {
// Compile a topologically ordered slice of a V2 program. Only the
// original stream's kernels and CPU transfers can be recorded. The
// parent's graph edges preserve execution order across device contexts.
class ParallelGraph {
    struct Definition {
        cudaGraph_t handle=nullptr;
        Definition()=default;
        Definition(const Definition&)=delete;
        ~Definition(){if(handle)cudaGraphDestroy(handle);}
    };
    Graph graph;
    size_t groups=0,nodes=0;
    uint64_t uses=0;
public:
    struct Arm {const Lane *lane;const Graph *span;};
    struct Slice {
        const Lane *lane;
        int segment;
        std::vector<int> after;  // indices in this slice list
    };
    bool active()const{return graph.exec!=nullptr;}
    template<class Fn>void build(const Lane &origin,const Program &p,
                                  const std::vector<Arm> &arms,Fn emit){
        require(arms.size()>1,"invalid graph fork");
        std::vector<Slice> bound;
        for(const auto &item:arms){
            const auto &part=*item.span;
            require(part.d==item.lane->device && part.id>=0 && part.exec && !part.event_in_graph &&
                    !part.wait_in_graph && part.limit==p.segments.at(part.id).end,
                    "branch is not a bound device segment");
            bound.push_back({item.lane,part.id,{}});
        }
        compose(origin,p,bound,emit);
    }
    template<class Fn>void compose(const Lane &origin,const Program &p,
                                    const std::vector<Slice> &parts,Fn emit){
        require(!active() && !parts.empty(),"invalid graph composition");
        origin.select();
        Definition parent;
        check(cudaGraphCreate(&parent.handle,0));
        std::vector<cudaGraphNode_t> outputs;
        std::vector<bool> leaves(parts.size(),true);
        size_t total=0;
        for(const auto &item:parts){
            const auto &lane=*item.lane;
            const auto &seg=p.segments.at(item.segment);
            require(seg.device==lane.device && seg.end>seg.first,"invalid graph segment");
            std::vector<cudaGraphNode_t> upstream;
            for(int pred:item.after){
                require(pred>=0 && size_t(pred)<outputs.size(),"dependency outside graph prefix");
                upstream.push_back(outputs[pred]);
                leaves[pred]=false;
            }
            for(int i=seg.first;i<seg.end;++i)
                require(p.ops.at(i).capturable,"uncapturable operation");
            lane.select();
            // The installed driver supports ordinary stream capture.
            // Reproduce a linear segment as explicit kernel / CPU memcpy
            // nodes in its original context while the parameters are live.
            Definition child;
            check(cudaStreamBeginCapture(lane.stream,cudaStreamCaptureModeThreadLocal));
            try{
                for(int i=seg.first;i<seg.end;++i)emit(p.ops.at(i),lane.stream);
            }catch(...){
                cudaStreamEndCapture(lane.stream,&child.handle);
                throw;
            }
            check(cudaStreamEndCapture(lane.stream,&child.handle));
            outputs.push_back(p60::graph::append_linear(parent.handle,child.handle,upstream,total,
                [](cudaError_t rc){check(rc);},[](bool ok,const char *why){require(ok,why);}));

        }
        origin.select();
        std::vector<cudaGraphNode_t> ends;
        for(size_t i=0;i<outputs.size();++i)if(leaves[i])ends.push_back(outputs[i]);
        if(ends.size()>1){
            cudaGraphNode_t join=nullptr;
            check(cudaGraphAddEmptyNode(&join,parent.handle,ends.data(),ends.size()));
        }
        graph.d=origin.device;
        check(cudaGraphInstantiate(&graph.exec,parent.handle,nullptr,nullptr,0));
        groups=parts.size();nodes=total;
    }
    void issue(const Lane &origin,Submit q={}){
        require(graph.d==origin.device && active(),"unbound graph fork");
        q.select(origin);
        q.launch(origin,graph);q.count(uses);
    }
    void clear()noexcept{
        if(!graph.exec)return;
        cudaSetDevice(graph.d);
        auto g=graph.exec;
        graph.exec=nullptr;
        cudaGraphExecDestroy(g);
    }
    void report(std::ostream &out,const char *key="bank_graph")const{
        out<<key<<" branches="<<groups<<" nodes="<<nodes<<" launches="<<uses<<"\n";
    }
};
}
