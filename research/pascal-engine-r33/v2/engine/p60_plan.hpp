#pragma once
#include "p60_registry.hpp"
#include "p60_block_flow.hpp"
#include <array>
#include <initializer_list>
#include <functional>
#include <set>
#include <climits>
namespace p60 {
// Half-open rows of a tensor, used both for fixed parameters and for
// partial input tiles. A short tile can leave participants with no rows.
struct RowRange {
    int start=0,size=0;
    static int cut(int rows,int i,int n){return int(int64_t(rows)*i/n);}
    static RowRange tile(int rows,int i,int n){
        const int a=cut(rows,i,n);
        return {a,cut(rows,i+1,n)-a};
    }
    static RowRange split(int rows,int i,int n,int grain=1){
        if(grain<=0 || n<=0 || i<0 || i>=n || rows%grain || rows/grain<n)
            throw std::invalid_argument("empty or unaligned split");
        const auto part=tile(rows/grain,i,n);
        return {part.start*grain,part.size*grain};
    }
};
enum class Dynamic:uint8_t { None, Token, Logits, Ranks, CachePosition, History };
struct Tensor {
    int device;             // -1 denotes a pinned host page
    size_t bytes;
    void *address;
    Dynamic dynamic;
    std::string role;
    int first=-1,last=-1;
    bool persistent=false;
    int pinned_view=-1; // A distinct device mapping of the same CPU allocation.
};
struct Node {
    Key key;
    Choice chosen;
    int device,segment;
    std::vector<int> input,output,dependencies;
    int bank=-1;
    // Kernel records are the actual eager fallback for an uncapturable segment.
    bool capturable=true;
};
struct Segment {int device,first,end; bool captured=false;int joined_to=-1;};
struct Program {
    std::vector<Node> ops;
    std::vector<Tensor> buffers;
    std::vector<Segment> segments;
    std::vector<int> writers;
    int buffer(int device,size_t bytes,void *pointer,Dynamic varies,const std::string &role,bool keep=false){
        if(!bytes || device< -1 || !pointer)throw std::invalid_argument("buffer binding");
        writers.push_back(-1);
        buffers.push_back({device,bytes,pointer,varies,role,-1,-1,keep});
        return int(buffers.size()-1);
    }
    int map_cpu(int d,int page,void *view){
        const Tensor b=buffers.at(page);
        if(d<0 || b.device!=-1 || !view)throw std::invalid_argument("mapped-page endpoint");
        int id=buffer(d,b.bytes,view,b.dynamic,b.role+".view",true);
        buffers[id].pinned_view=page;
        return id;
    }
    int segment(int device){
        segments.push_back({device,int(ops.size()),int(ops.size())});
        return int(segments.size()-1);
    }
    int add(int s,const Key &key,Choice kernel,std::vector<int> in,std::vector<int> out,int bank=-1,
            std::vector<int> after={},bool capture=true){
        if(s<0 || s+1!=int(segments.size()) || !key.valid() || kernel.impl==Kernel::Unsupported)
            throw std::invalid_argument("no legal bound operation");
        const int at=int(ops.size()),d=segments[s].device;
        std::set<int> deps(after.begin(),after.end());
        auto use=[&](int id,bool writes){
            auto &t=buffers.at(id);
            if(t.device!=d && !(t.device==-1 && kernel.impl==Kernel::HostBridge))
                throw std::invalid_argument("foreign device pointer");
            const int key=t.pinned_view>=0?t.pinned_view:id;
            if(writers[key]>=0 && writers[key]!=at)deps.insert(writers[key]);
            if(key!=id && writers[id]>=0 && writers[id]!=at)deps.insert(writers[id]);
            if(t.first<0)t.first=at;
            t.last=at;
            if(t.pinned_view>=0){
                auto &host=buffers.at(t.pinned_view);
                if(host.first<0)host.first=at;
                host.last=at;
            }
            if(writes)writers[key]=writers[id]=at;
        };
        for(int id:in)use(id,false);
        for(int id:out)use(id,true);
        for(int e:deps)if(e<0 || e>=at)throw std::invalid_argument("noncausal graph");
        ops.push_back({key,kernel,d,s,std::move(in),std::move(out),{deps.begin(),deps.end()},bank,capture});
        segments[s].end=at+1;
        return at;
    }
    // For two ordered node runs on the same owner stream, retain the
    // physical reuse edge even if the tensors have different roles.
    void reuse_after(int source,int next){
        const auto &a=buffers.at(source),&b=buffers.at(next);
        if(a.dynamic!=Dynamic::Token || b.dynamic!=Dynamic::Token || a.persistent || b.persistent ||
           a.address!=b.address || a.device!=b.device || a.last<0 || a.last>=b.first)
            throw std::logic_error("overlapping token workspace lifetimes");
        auto &deps=ops[b.first].dependencies;
        if(std::find(deps.begin(),deps.end(),a.last)==deps.end())deps.push_back(a.last);
    }
    // A fused consumer may import a producer's already allocated leaves.
    // Keep the CPU page and its mapped GPU view distinct, just as in the
    // producer. Both compiled programs retain the same physical allocation.
    int import_view(const Program &src,int id){
        const auto &v=src.buffers.at(id);
        if(v.pinned_view<0)return buffer(v.device,v.bytes,v.address,v.dynamic,v.role,true);
        const auto &h=src.buffers.at(v.pinned_view);
        int host=buffer(h.device,h.bytes,h.address,h.dynamic,h.role,true);
        return map_cpu(v.device,host,v.address);
    }
    // Specialize an owner segment to durable writes. Preserve the
    // dependency closure, including explicitly declared order edges,
    // without issuing discarded consumers. Other lanes retain the same
    // packet and event protocol. A narrower state implementation may
    // name the subset of operands it actually reads from its producer.
    struct Writes {
        std::vector<int> kept;
        int removed=0;
        template<class Emit>void each(const Program &p,Emit emit)const{
            for(int i:kept)emit(p.ops.at(i));
        }
    };
    Writes writes(int segment,int narrowed=-1,const std::vector<int> &needs={})const{
        const auto &s=segments.at(segment);
        std::vector<char> used(s.end-s.first);
        Writes result;
        for(int i=s.end;i-->s.first;){
            const auto &n=ops.at(i);
            bool required=used[i-s.first];
            for(int t:n.output)required|=buffers.at(t).dynamic==Dynamic::History;
            if(!required){++result.removed;continue;}
            result.kept.push_back(i);
            for(int j:n.dependencies)if(j>=s.first){
                if(i==narrowed){
                    bool reads=false;
                    for(int t:ops[j].output)reads|=std::find(needs.begin(),needs.end(),t)!=needs.end();
                    if(!reads)continue;
                }
                used.at(j-s.first)=1;
            }
        }
        if(result.kept.empty())throw std::logic_error("missing durable writer");
        std::reverse(result.kept.begin(),result.kept.end());
        return result;
    }
    // Lower data and explicit control edges into cross-stream waits. The
    // frontier for a stream is the latest segment seen on every other
    // stream. Descending producer order removes already-transitive waits
    // without changing execution order within any one stream.
    std::vector<std::vector<int>> dependencies(const std::vector<int> &stream)const{
        if(stream.size()!=segments.size() || stream.empty())throw std::invalid_argument("stream binding");
        const int count=*std::max_element(stream.begin(),stream.end())+1;
        std::vector<std::vector<int>> after(segments.size()),clock(segments.size());
        std::vector<int> tail(count,-1);
        for(int i=0;i<int(segments.size());++i){
            auto &now=clock[i];
            const int lane=stream[i];
            int prev=tail.at(lane);
            if(prev<0)now.assign(count,-1);else now=clock[prev];
            std::set<int,std::greater<int>> upstream;
            for(int j=segments[i].first;j<segments[i].end;++j){
                for(int p:ops[j].dependencies)if(ops[p].segment!=i)upstream.insert(ops[p].segment);
            }
            for(int source:upstream){
                if(now[stream[source]]>=source)continue;
                after[i].push_back(source);
                for(int k=0;k<count;++k)now[k]=std::max(now[k],clock[source][k]);
            }
            std::reverse(after[i].begin(),after[i].end());
            tail[lane]=now[lane]=i;
        }
        return after;
    }
    void dump(std::ostream &s) const {
        for(size_t i=0;i<buffers.size();++i){
            auto &b=buffers[i];
            s<<"tensor "<<i<<" "<<b.role<<" device="<<b.device<<" bytes="<<b.bytes<<" dynamic="<<int(b.dynamic)
             <<" first="<<b.first<<" last="<<b.last<<" keep="<<b.persistent<<" cpu_alias="<<b.pinned_view<<"\n";
        }
        for(size_t i=0;i<ops.size();++i){
            auto &n=ops[i];
            if(n.chosen.impl==Kernel::SharedRouted)s<<"gate_grid layout="<<n.key.semantics<<" outputs="<<n.output.size()<<"\n";
            if(n.key.op==Op::ResidualNorm)s<<"residual_pair columns="<<n.key.columns<<" participants="<<n.key.shards<<" outputs="<<n.output.size()<<"\n";
            if(n.chosen.impl==Kernel::StageState)s<<"stage_state threads=192\n";
            if(n.chosen.impl==Kernel::NormLeaves)s<<"norm_leaves rows=16\n";
            if(n.chosen.impl==Kernel::RemoteLeaves)s<<"remote_leaf rows=8\n";
            if(n.key.op==Op::Down && (n.bank>=0 || n.key.activation==Act::ShiftedGLU)){
                const bool bias=n.key.layout==Layout::BiasedRow && n.key.activation==Act::ShiftedGLU;
                s<<"expert_bank layout="<<int(n.key.layout)<<" width="<<n.key.columns
                 <<" selected="<<n.key.k<<" weighted="<<int(bias && (n.key.semantics&16u))<<"\n";
            }
            s<<"node "<<i<<" key="<<n.key.identity()<<" impl="<<int(n.chosen.impl)
             <<" threads="<<n.chosen.threads<<" device="<<n.device<<" graph="<<(segments.at(n.segment).joined_to>=0?segments.at(n.segment).joined_to:n.segment)
             <<" capture="<<segments.at(n.segment).captured<<" fallback=eager ";
            for(auto &pair:{std::make_pair("deps",&n.dependencies),std::make_pair("in",&n.input),std::make_pair("out",&n.output)}){
                s<<pair.first<<"=";for(int id:*pair.second)s<<id<<',';s<<' ';
            }
            s<<"\n";
        }
    }
};
// The same byte offsets are used to price a topology and to materialize
// the selected tensors. Zero sizes are absent branches. Do not alias live
// regions, even across two streams using the same physical device.
template<size_t N>struct WorkspaceLayout {
    struct Slot {size_t offset=0,bytes=0;};
    std::array<Slot,N> spans{};
    size_t bytes=0,payload=0,count=0,reused=0;
    // A planner may identify views from mutually exclusive, stream-ordered
    // phases. Identity in the IR stays per view. Reserve the largest extent
    // in each chain and retain separate byte limits on all its bindings.
    using Transition=std::pair<size_t,size_t>;
    void pack(const std::array<size_t,N> &sizes,std::initializer_list<Transition> reuse={}){
        bytes=payload=count=reused=0;
        std::array<size_t,N> owner,extent{};
        for(size_t i=0;i<N;++i)owner[i]=i;
        for(auto step:reuse){
            auto from=step.first,to=step.second;
            if(from>=to || to>=N || owner[to]!=to)throw std::invalid_argument("workspace slot order");
            owner[to]=owner[from];
        }
        for(size_t j=0;j<N;++j)extent[owner[j]]=std::max(extent[owner[j]],sizes[j]);
        for(size_t j=0;j<N;++j){
            if(owner[j]==j && extent[j]){
                if(bytes>SIZE_MAX-127)throw std::overflow_error("workspace alignment");
                const size_t start=(bytes+127)&~size_t(127);
                if(extent[j]>SIZE_MAX-start)throw std::overflow_error("workspace size");
                spans[j]={start,sizes[j]};
                bytes=start+extent[j];payload+=extent[j];
            }else spans[j]={owner[j]!=j?spans[owner[j]].offset:0,sizes[j]};
            if(sizes[j])++count;
            if(sizes[j]>SIZE_MAX-reused)throw std::overflow_error("workspace logical bytes");
            reused+=sizes[j];
        }
        reused-=payload;
    }
    void dump(std::ostream &out,const char *kind)const{
        out<<kind<<" views="<<count<<" allocations=1 bytes="<<bytes<<" padding="<<padding()
           <<" reused_bytes="<<reused<<"\n";
    }
    size_t padding()const{return bytes-payload;}
};
struct Memory {
    uint64_t owner=0,worker=0,pinned=0;
};
} // namespace p60

