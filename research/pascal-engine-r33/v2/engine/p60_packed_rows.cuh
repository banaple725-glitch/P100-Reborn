#pragma once
#include "p60_schedule.cuh"
#include "p60_stage_time.cuh"
#include "p60_runtime.cuh"
#include "p60_host_input.cuh"
#include "p60_r14.cuh"
#include "p60_gdn_sections.cuh"
#include <memory>
namespace p60 { namespace dense {
// A full output row has a single writer. The owner produces the original
// packed FP16 activation and can run unrelated work until consume().
class PackedRows {
    struct Panel {
        Lane lane;
        Storage matrix,input;
        Graph graph;
        const uint4 *source=nullptr;
        float *dst=nullptr;
        int first=0,rows=0;
        Panel(int d,DecoderStreams &pool):lane(d,&pool,-2){}
    };
    std::vector<std::unique_ptr<Panel>> active;
    Storage result;
    std::vector<int> cpu_slices,ends;
    const uint4 *mapped=nullptr;
    float *destination=nullptr;
    static constexpr int Width=2048;
    static void emit(Panel &a,const Node &n,cudaStream_t stream){
        switch(n.chosen.impl){
        case Kernel::PanelLoad:
            tree::request<1><<<128,128,0,stream>>>(a.source,a.input.get<uint4>(),a.matrix.get<uint4>());
            break;
        case Kernel::PanelProduct:
            fast::gp100_dense_gemv<256,1,false,0,true><<<a.rows/4,256,0,stream>>>(
                 a.matrix.get<uint4>(),a.input.get<uint4>(),a.dst,256,a.rows,256,a.rows);
            break;
        default:throw std::runtime_error("unbound packed panel");
        }
        check(cudaGetLastError());
    }
    Key key(Op op,int rows,int cols,int cc)const{
        Key k;k.op=op;k.cc=cc;k.layout=Layout::PackedRows;k.shards=int(active.size());
        k.align=16;k.rows=rows;k.columns=k.ld=cols;k.semantics=1;
        k.sum=op==Op::Gemv?Sum::LegacyDenseF16:Sum::OrderedF32;
        k.input=k.weights=op==Op::Join?Scalar::F32:Scalar::F16;
        k.output=op==Op::TransferIn?Scalar::F16:Scalar::F32;
        return k;
    }
public:
    static uint64_t bytes(int rows){return uint64_t(rows)*Width*2+Width*2;}
    int pieces()const{return int(active.size());}
    bool enabled()const{return !active.empty();}
    void create(DecoderStreams &streams,Program &p,const Registry &db,const Lane &owner,
                const std::vector<Device> &cards,const half *packed,int total,float *output,bool alias_only=false){
        require(packed && (alias_only?!output:bool(output)) && !enabled() && !cards.empty() && cards.size()<=4 &&
                total%int(4*cards.size())==0,"invalid disjoint row layout");
        auto *page=const_cast<half*>(packed);
        int request=p.buffer(-1,Width*2,page,Dynamic::Token,"panels.published",true);
        result.reserve(-1,size_t(total)*4,true);
        for(auto &d:cards){
            require(d.id!=owner.device && d.cc==60,"row team device");
            for(auto &a:active)require(a->lane.device!=d.id,"duplicate row device");
            auto side=std::make_unique<Panel>(d.id,streams);
            side->rows=total/int(cards.size());
            side->first=int(active.size())*side->rows;
            side->matrix.reserve(d.id,size_t(side->rows)*Width*2);
            side->input.reserve(d.id,Width*2);
            active.push_back(std::move(side));
        }
        for(size_t j=0;j<active.size();j++){
            auto &a=*active[j];
            auto &d=cards[j];a.lane.select();
            void *x=nullptr,*out=nullptr;
            check(cudaHostGetDevicePointer(&x,page,0));
            check(cudaHostGetDevicePointer(&out,result.p,0));
            a.source=static_cast<const uint4*>(x);
            a.dst=static_cast<float*>(out)+a.first;
            const int segment=p.segment(d.id);
            int in=p.map_cpu(d.id,request,x);
            int w=p.buffer(d.id,a.matrix.bytes,a.matrix.p,Dynamic::None,"panels.weights",true);
            int local=p.buffer(d.id,a.input.bytes,a.input.p,Dynamic::Token,"panels.input");
            cpu_slices.push_back(p.buffer(-1,a.rows*4,result.get<float>(4ull*a.first),Dynamic::Token,"panels.reply",true));
            int response=p.map_cpu(d.id,cpu_slices.back(),a.dst);
            auto copy=key(Op::TransferIn,1,Width,d.cc);
            p.add(segment,copy,db.bind(copy),{in,w},{local});
            auto mv=key(Op::Gemv,a.rows,Width,d.cc);
            ends.push_back(p.add(segment,mv,db.bind(mv),{local,w},{response}));
            a.graph.bind(p,segment,a.lane,true,[&](const Node &n,cudaStream_t s){emit(a,n,s);},1,true);
        }
        owner.select();
        void *view=nullptr;check(cudaHostGetDevicePointer(&view,result.p,0));
        mapped=static_cast<const uint4*>(view);destination=output;
    }
    void load(std::istream &f,size_t offset,int start,int rows){
        int filled=0;
        for(auto &a:active){
            const int lo=std::max(a->first,start),hi=std::min(a->first+a->rows,start+rows);
            if(lo>=hi)continue;
            int left=hi-lo,block=lo;
            std::vector<half> staging(size_t(std::min(2048,left))*Width);
            f.seekg(offset+size_t(lo-start)*Width*2);
            while(left){
                const int n=std::min(2048,left);
                const size_t bytes=size_t(n)*Width*2;
                require(bool(f.read(reinterpret_cast<char*>(staging.data()),bytes)),"short packed panel");
                a->matrix.put(staging.data(),bytes,size_t(block-a->first)*Width*2);
                left-=n;block+=n;filled+=n;
            }
        }
        require(filled==rows,"incomplete packed panel");
    }
    const float *host_result()const{
        require(enabled() && mapped && !destination,"unbound row packet");
        return reinterpret_cast<const float*>(mapped);
    }
    std::vector<int> inputs(Program &p,int owner)const{
        std::vector<int> aliases;
        for(size_t j=0;j<cpu_slices.size();++j){
            const int slot=cpu_slices[j];
            auto *base=static_cast<char*>(result.p);
            size_t offset=static_cast<char*>(p.buffers.at(slot).address)-base;
            auto *address=reinterpret_cast<char*>(const_cast<uint4*>(mapped))+offset;
            int view=p.map_cpu(owner,slot,address);
            p.writers[view]=ends.at(j);
            aliases.push_back(view);
        }
        return aliases;
    }
    void connect(Program &p,const Registry &db,int segment,int device,int cc,int y){
        std::vector<int> in;
        for(int source:cpu_slices){
            auto *at=static_cast<char*>(p.buffers.at(source).address);
            const size_t off=at-static_cast<char*>(result.p);
            auto *view=reinterpret_cast<char*>(const_cast<uint4*>(mapped))+off;
            in.push_back(p.map_cpu(device,source,view));
        }
        auto k=key(Op::Join,1,int(result.bytes/4),cc);
        p.add(segment,k,db.bind(k),in,{y},-1,ends);
    }
    void launch(const Program &p,const Lane &main,StageTrace *clock=nullptr,Submit q={})const{
        for(auto &a:active){
            auto &l=a->lane;q.select(l);q.wait(l,main);
            auto mark=clock?clock->open(l,"panel",pieces()):StageTrace::Mark{};
            q.issue(a->graph,p,l,[&](const Node &n,cudaStream_t s){emit(*a,n,s);});
            mark.close();
            if(!a->graph.event_in_graph)q.publish(l);
        }
        q.select(main);
        for(auto &a:active)q.wait(main,a->lane);
    }
    void consume(cudaStream_t stream)const{
        require(destination && mapped,"missing materialized output");
        relay::HostInput::copy(mapped,destination,int(result.bytes),128,stream);
    }
};
}}
