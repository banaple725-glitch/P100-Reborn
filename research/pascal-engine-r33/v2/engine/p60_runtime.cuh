#pragma once
#include "p60_kernels.cuh"
#include "p60_plan.hpp"
#include "p60_arrival_edges.cuh"
#include "p60_linear_graph.cuh"
#include <tuple>
#include <unistd.h>
#include <memory>
#include <map>
#include <cstdlib>
#include <cstring>
#include <functional>
namespace p60 {
struct Limits {int id; uint64_t reserve,state;double dram_bytes_us=0,host_bytes_us=0,launch_us=0;};
inline Device query(const Limits &limit){
    int d=limit.id;
    check(cudaSetDevice(d));
    cudaDeviceProp p;check(cudaGetDeviceProperties(&p,d));
    int cc=p.major*10+p.minor;require(pascal_cc(cc),"unsupported Pascal capability");
    size_t free,total;check(cudaMemGetInfo(&free,&total));
    char bus[48];check(cudaDeviceGetPCIBusId(bus,sizeof(bus),d));
    unsigned dom=0,link=0,slot=0,fn=0;
    if(std::sscanf(bus,"%x:%x:%x.%x",&dom,&link,&slot,&fn)==4)
        std::snprintf(bus,sizeof(bus),"%04x:%02x:%02x.%x",dom,link,slot,fn);
    std::string sys="/sys/bus/pci/devices/"+std::string(bus);
    int numa=-1,root=-1;
    std::ifstream(sys+"/numa_node")>>numa;
    auto link_rate=[](const std::string &path){
        int lanes=0;
        double speed=0.;
        std::ifstream(path+"/current_link_width")>>lanes;
        std::ifstream(path+"/current_link_speed")>>speed;
        // GT/s times lanes / 8. Use 80% of the raw rate as a DMA
        // payload estimate. A path measurement is accounted separately.
        return lanes>0 && speed>0. && std::isfinite(speed)?100.*speed*lanes:0.;
    };
    double upstream=0.;
    char target[PATH_MAX];
    if(realpath(sys.c_str(),target)){
        unsigned rootDomain=0,rootBus=0,port=0,portFn=0;
        // PCI domain and bus alone would merge all three upstream ports on this host.
        if(std::sscanf(target,"/sys/devices/pci%*x:%*x/%x:%x:%x.%x/",&rootDomain,&rootBus,&port,&portFn)==4)
            root=int((rootDomain<<16)|(rootBus<<8)|(port<<3)|portFn);
        if(root>=0){
            char root_name[64];
            std::snprintf(root_name,sizeof(root_name),"%04x:%02x:%02x.%x",rootDomain,rootBus,port,portFn);
            upstream=link_rate("/sys/bus/pci/devices/"+std::string(root_name));
        }
    }
    // Only an estimate when there is no calibrated profile, never a measured result.
    double max_rate=2.*p.memoryClockRate/1000.*p.memoryBusWidth/8.;
    Device card{d,cc,root,numa,total,free,limit.reserve,limit.state,limit.dram_bytes_us>0?limit.dram_bytes_us:max_rate,
                limit.host_bytes_us,limit.launch_us};
    // CUDA Pascal Tuning Guide, SM instruction scheduling. clockRate is
    // a nominal hardware property in kHz. It does not change any clocks.
    const int fp32_lanes=cc==60?64:128;
    card.fp32_ops_us=2.*p.multiProcessorCount*fp32_lanes*p.clockRate/1000.;
    card.link_bytes_us=link_rate(sys);
    card.root_bytes_us=upstream;
    return card;
}
struct Buffer {
    int d=-1;void *p=nullptr;size_t bytes=0;
    template<class T> T *get(size_t offset=0) const {
        require(p && offset<bytes,"buffer offset");return reinterpret_cast<T*>(static_cast<char*>(p)+offset);
    }
    Buffer view(size_t at,size_t n)const{
        require(p && at<=bytes && n && n<=bytes-at,"buffer subrange");
        return {d,static_cast<char*>(p)+at,n};
    }
};
struct Storage : Buffer {
private:
    bool view_only=false;
public:
    Storage()=default;
    Storage(const Storage &)=delete;Storage&operator=(const Storage &)=delete;
    void reserve(int device,size_t n,bool mapped=false){
        require(!p && n,"invalid allocation");d=device;bytes=n;
        if(d<0)check(cudaHostAlloc(&p,n,cudaHostAllocPortable|(mapped?cudaHostAllocMapped:0)));
        else {check(cudaSetDevice(d));check(cudaMalloc(&p,n));}
    }
    void put(const void *src,size_t n,size_t at=0)const {
        require(p && src && d>=0 && at<=bytes && n<=bytes-at,"weight dimensions");
        check(cudaSetDevice(d));
        check(cudaMemcpy(get<char>(at),src,n,cudaMemcpyHostToDevice));
    }
    // Own one CUDA allocation for this workspace. Descriptors borrow
    // disjoint subranges for the full lifetime of the captured graph.
    template<size_t N>void materialize(int device,const WorkspaceLayout<N> &layout,
                                      const std::array<Storage*,N> &fields){
        require(device>=0 && layout.bytes,"device workspace");
        reserve(device,layout.bytes);
        for(size_t j=0;j<N;++j){
            auto s=layout.spans[j];
            if(!s.bytes)continue;
            auto *v=fields[j];
            require(v && !v->p && s.offset<=bytes && s.bytes<=bytes-s.offset,"workspace binding");
            static_cast<Buffer&>(*v)=view(s.offset,s.bytes);
            v->view_only=true;
        }
    }
    ~Storage(){if(p && !view_only){if(d<0)cudaFreeHost(p);else {cudaSetDevice(d);cudaFree(p);}}}
};
// One stream for each (device, task) in a sequential decoder span.
// -1 denotes compute. Ingress is keyed by the source device. For ranked
// returns the owner's own ordinal names the single upload stream.
struct DecoderStreams {
    std::map<std::pair<int,int>,cudaStream_t> handles;
    DecoderStreams()=default;
    DecoderStreams(const DecoderStreams&)=delete;
    cudaStream_t get(int device,int task){
        auto &handle=handles[{device,task}];
        if(!handle)check(cudaStreamCreateWithFlags(&handle,cudaStreamNonBlocking));
        return handle;
    }
    ~DecoderStreams(){
        for(auto &entry:handles)if(entry.second){
            cudaSetDevice(entry.first.first);
            cudaStreamDestroy(entry.second);
        }
    }
};
struct Lane {
    int device;
    bool owned;
    cudaStream_t stream=nullptr;
    cudaEvent_t done=nullptr;
    // An event belongs to one layer even if the stream belongs to a span.
    explicit Lane(int d,DecoderStreams *pool=nullptr,int task=-1):device(d),owned(!pool){
        select();
        if(pool)stream=pool->get(d,task);
        else check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        try{check(cudaEventCreateWithFlags(&done,cudaEventDisableTiming));}catch(...){if(owned)cudaStreamDestroy(stream);throw;}
    }
    Lane(const Lane &)=delete;
    ~Lane(){cudaSetDevice(device);if(owned)cudaStreamDestroy(stream);cudaEventDestroy(done);}
    void select() const {check(cudaSetDevice(device));}
    void publish() const {check(cudaEventRecord(done,stream));}
    void wait(const Lane &source)const {check(cudaStreamWaitEvent(stream,source.done,0));}
};
// A single predecessor can be consumed when the segment is recorded.
// A multi-producer join becomes known only after the block plan is lowered.
struct EventPolicy {
    const bool wait=std::getenv("P60_GRAPH_WAIT")!=nullptr;
    const bool signal=wait || std::getenv("P60_GRAPH_SIGNAL")!=nullptr;
    cudaEvent_t ready(const Lane &source)const{return wait?source.done:nullptr;}
};
struct Graph {
    int d=-1,id=-1,limit=-1;
    bool event_in_graph=false,wait_in_graph=false;
    cudaGraphExec_t exec=nullptr;
    // Only the optional multi-input pass needs a graph definition. Each
    // phase has its own definition. Events continue to belong to the lanes.
    struct Recipes {
        cudaGraph_t captured=nullptr;
        int device;
        using JoinKey=std::tuple<bool,uintptr_t,std::vector<cudaEvent_t>>;
        std::map<JoinKey,cudaGraphExec_t> joined;
        int pure=-1,chain=-1;
        bool independent(){
            if(pure>=0)return pure!=0;
            check(cudaSetDevice(device));
            size_t n=0;
            check(cudaGraphGetNodes(captured,nullptr,&n));
            std::vector<cudaGraphNode_t> nodes(n);
            if(n)check(cudaGraphGetNodes(captured,nodes.data(),&n));
            pure=n?1:0;
            for(auto node:nodes){
                cudaGraphNodeType type;
                check(cudaGraphNodeGetType(node,&type));
                if(type!=cudaGraphNodeTypeKernel && type!=cudaGraphNodeTypeMemcpy &&
                   type!=cudaGraphNodeTypeMemset){pure=0;break;}
            }
            return pure!=0;
        }
        // Only a single-device linear sequence of kernels can be moved.
        // A launch with its own wait, publication or memory transaction
        // retains its original stream position.
        bool kernel_chain(){
            if(chain>=0)return chain!=0;
            chain=0;
            if(!independent())return false;
            size_t n=0,roots=0;
            check(cudaGraphGetRootNodes(captured,nullptr,&roots));
            if(roots!=1)return false;
            check(cudaGraphGetNodes(captured,nullptr,&n));
            std::vector<cudaGraphNode_t> nodes(n);
            check(cudaGraphGetNodes(captured,nodes.data(),&n));
            for(auto node:nodes){
                cudaGraphNodeType type;
                check(cudaGraphNodeGetType(node,&type));
                if(type!=cudaGraphNodeTypeKernel)return false;
                size_t edges=0;
                check(cudaGraphNodeGetDependentNodes(node,nullptr,&edges));
                if(edges>1)return false;
            }
            chain=1;
            return true;
        }
        ~Recipes(){
            cudaSetDevice(device);
            for(const auto &v:joined)cudaGraphExecDestroy(v.second);
            if(captured)cudaGraphDestroy(captured);
        }
        cudaGraphExec_t add(std::vector<cudaEvent_t> waits,bool siblings=false,cudaGraph_t lead=nullptr){
            JoinKey key{siblings,reinterpret_cast<uintptr_t>(lead),std::move(waits)};
            auto found=joined.find(key);
            if(found!=joined.end())return found->second;
            check(cudaSetDevice(device));
            struct Clone {
                cudaGraph_t g=nullptr;
                ~Clone(){if(g)cudaGraphDestroy(g);}
            } copy;
            check(cudaGraphClone(&copy.g,captured));
            size_t n=0;
            check(cudaGraphGetRootNodes(copy.g,nullptr,&n));
            require(n>0,"empty join target");
            std::vector<cudaGraphNode_t> roots(n);
            check(cudaGraphGetRootNodes(copy.g,roots.data(),&n));
            if(lead){
                // The preceding graph and the already issued remote
                // returns are independent. Every consumer root needs both.
                size_t total=0;
                auto end=graph::append_linear<true>(copy.g,lead,{},total,
                    [](cudaError_t rc){check(rc);},[](bool ok,const char *why){require(ok,why);});
                std::vector<cudaGraphNode_t> incoming(n,end);
                check(cudaGraphAddDependencies(copy.g,incoming.data(),roots.data(),n));
            }
            const auto &events=std::get<2>(key);
            check(backend::arrivals(copy.g,events.data(),events.size(),roots.data(),siblings?0:n));
            cudaGraphExec_t result=nullptr;
            check(cudaGraphInstantiate(&result,copy.g,nullptr,nullptr,0));
            joined.emplace(std::move(key),result);
            return result;
        }
    };
    std::unique_ptr<Recipes> recipes;
    Graph()=default;Graph(const Graph&)=delete;
    ~Graph(){if(exec){cudaSetDevice(d);cudaGraphExecDestroy(exec);}}
    template<class Fn>void record(const Lane &lane,Fn launch){
        recipes.reset();d=lane.device;lane.select();
        cudaError_t begin=cudaStreamBeginCapture(lane.stream,cudaStreamCaptureModeThreadLocal);
        if(begin==cudaErrorStreamCaptureUnsupported || begin==cudaErrorNotSupported){cudaGetLastError();return;}
        check(begin);
        cudaGraph_t g=nullptr;
        try{
            launch(lane.stream);
        }catch(...){
            cudaStreamEndCapture(lane.stream,&g);if(g)cudaGraphDestroy(g);
            throw;
        }
        auto end=cudaStreamEndCapture(lane.stream,&g);
        if(end==cudaErrorStreamCaptureInvalidated || end==cudaErrorNotSupported){if(g)cudaGraphDestroy(g);cudaGetLastError();return;}
        check(end);
        auto result=cudaGraphInstantiate(&exec,g,nullptr,nullptr,0);
        if(result==cudaSuccess && std::getenv("P60_JOIN_MIN")){
            recipes=std::make_unique<Recipes>();
            recipes->device=d;recipes->captured=g;
        }else cudaGraphDestroy(g);
        if(result==cudaErrorNotSupported){cudaGetLastError();exec=nullptr;return;}
        check(result);
    }
    template<class Fn>void bind(Program &p,int seg,const Lane &lane,bool enable,Fn issue,int segments=1,bool publish=false,cudaEvent_t ready=nullptr){
        event_in_graph=wait_in_graph=false;
        id=seg;d=lane.device;lane.select();
        require(segments>=1,"empty segment span");
        const int first=p.segments.at(id).first;
        limit=first;
        for(int j=0;j<segments;j++){
            auto &part=p.segments.at(id+j);
            require(part.device==d && part.first==limit && part.first<part.end,"non-contiguous or foreign segment");
            limit=part.end;part.captured=false;part.joined_to=-1;
        }
        for(int i=first;i<limit;++i)enable=enable && p.ops[i].capturable;
        if(!enable)return;
        record(lane,[&](cudaStream_t stream){
            if(ready)check(cudaStreamWaitEvent(stream,ready,cudaEventWaitExternal));
            for(int i=first;i<limit;++i)issue(p.ops[i],stream);
            if(publish)check(cudaEventRecordWithFlags(lane.done,stream,cudaEventRecordExternal));
        });
        if(!exec)return;
        event_in_graph=publish;wait_in_graph=ready!=nullptr;
        for(int j=0;j<segments;j++){
            auto &part=p.segments.at(id+j);
            part.captured=true;part.joined_to=j?id:-1;
        }
    }
    // Reissue the exact selected kernels of an already-bound, local segment
    // while recording a larger graph. Event boundaries remain at the caller.
    template<class Fn>int append(const Program &p,const Lane &lane,cudaStream_t stream,Fn fn)const{
        require(exec && id>=0 && !event_in_graph && !wait_in_graph && d==lane.device && lane.stream==stream,
                "cannot join a foreign or event-bearing segment");
        const int first=p.segments.at(id).first;
        for(int i=first;i<limit;++i)fn(p.ops.at(i),stream);
        return limit-first;
    }
    template<class Fn>void issue(const Program &p,const Lane &lane,Fn launch)const{
        if(exec)check(cudaGraphLaunch(exec,lane.stream));
        else {
            const auto &part=p.segments[id];
            for(int i=part.first;i<limit;++i)launch(p.ops[i],lane.stream);
        }
    }
};
} // namespace p60

