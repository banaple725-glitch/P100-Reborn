#pragma once
#include "p60_schedule.cuh"
#include "p60_file.cuh"
#include "p60_row_cost.cuh"
#include "p60_stage_time.cuh"
namespace p60 { namespace text {
// Whole rows only. No cross-card partial sums. Weights go straight from the
// model's host tensor into their final storage at bind time. In-flight input
// and return pages live until the entire owner front segment has completed.
template<bool ReadHost>static __global__ void row_page(uint4 *dst,const uint4 *src,int count){
    const unsigned i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<unsigned(count))dst[i]=ReadHost?__ldcv(src+i):src[i];
}
struct RowTeam {
    struct Slice {
        int first=0,rows=0,id=-1,cc=0;
        std::unique_ptr<Lane> lane;
        Storage matrix,x,y;
        Graph graph;
    };
    std::vector<std::unique_ptr<Slice>> sides;
    Storage request,reply;
    Graph lead;
    cudaEvent_t ready=nullptr;
    int send=-1,receive=-1,here=0,columns=0,rows=0;
    int merge_limit=0,local_rows=-1,reply_view=-1;
    std::vector<int> reply_writers;
    std::vector<Device> devices;
    Device home{};
    RowCost pricing;
    const bool graph_wait=EventPolicy{}.wait;
    const bool mapped=std::getenv("P60_MAP_FRONT")!=nullptr;
    const bool prepost=mapped && std::getenv("P60_POST_FRONT")!=nullptr;
    const bool direct=mapped && std::getenv("P60_DIRECT_FRONT")!=nullptr;
    const bool automatic=std::getenv("P60_PRICE_FRONT")!=nullptr;
    std::map<int,void*> host_views;
    DecoderStreams *pool=nullptr;
    bool active()const{return !sides.empty();}
    ~RowTeam(){if(ready){cudaSetDevice(lead.d);cudaEventDestroy(ready);}}
    void reserve(const std::vector<Device>&cards,const LayoutPlan &placement,int owner,DecoderStreams *streams){
        if(!std::getenv("P60_FRONT_CARDS"))return;
        pool=streams;
        for(auto &d:cards)if(d.id==owner)home=d;
        for(auto d:cards)if(d.id!=owner){
            auto &banks=placement.placement.banks;
            auto it=std::find_if(banks.begin(),banks.end(),[&](const Bank &b){return b.device==d.id;});
            if(it!=banks.end())d.reserved+=it->bytes+placement.memory.worker;
            if(d.remaining())devices.push_back(d);
        }
        std::stable_sort(devices.begin(),devices.end(),[](const Device &a,const Device &b){
            return std::tie(a.host_p90,a.host_median)<std::tie(b.host_p90,b.host_median);
        });
    }
    bool split(int owner,int h,int n,const Registry &db){
        if(devices.empty() || n<256 || n%4 || h%4)return false;
        const int cap=std::min({int(devices.size())+1,std::stoi(std::getenv("P60_FRONT_CARDS")),n/128});
        RowCost::Distribution allocation;
        if(automatic)allocation=pricing.assign(home,devices,db,h,n,cap);
        const int requested=automatic?int(allocation.rows.size()):cap;
        for(int count=requested;count>=2;--count){
            const int equal=(n/count/4)*4;
            const uint64_t need=uint64_t(equal)*h*2+4ull*(h+equal);
            std::vector<Device> peers;
            if(automatic){
                for(int j=1;j<count;++j)peers.push_back(devices.at(allocation.ids.at(j)));
            }else for(const auto &d:devices)if(d.remaining()>=need)peers.push_back(d);
            if(int(peers.size())<count-1)continue;
            here=automatic?allocation.rows[0]:n-equal*(count-1);rows=n;columns=h;
            int first=here;
            request.reserve(-1,4ull*h,mapped);reply.reserve(-1,4ull*(n-here),mapped);
            for(int j=0;j<count-1;++j){
                const int part=automatic?allocation.rows[j+1]:equal;
                auto &card=peers[j];
                auto slice=std::make_unique<Slice>();
                slice->first=first;first+=part;slice->rows=part;slice->cc=card.cc;
                slice->lane=std::make_unique<Lane>(card.id,pool,-2);
                slice->matrix.reserve(card.id,size_t(part)*h*2);
                slice->x.reserve(card.id,4ull*h);if(!direct)slice->y.reserve(card.id,4ull*part);
                sides.emplace_back(std::move(slice));
            }
            require(first==n,"incomplete row assignment");
            check(cudaSetDevice(owner));
            check(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
            return true;
        }
        return false;
    }
    void upload(Storage &base,const half *src,int first,int count)const{
        const int end=first+count;
        auto part=[&](Storage &dst,int start,int stop){
            const int a=std::max(first,start),b=std::min(end,stop);
            if(a<b)dst.put(src+size_t(a-first)*columns,size_t(b-a)*columns*2,size_t(a-start)*columns*2);
        };
        part(base,0,here);
        for(auto &p:sides)part(p->matrix,p->first,p->first+p->rows);
    }
    void describe(Program &p,const Registry &db,int &seg,Key key,int d,int weights,int input,
                  Storage &output,const std::vector<int>&targets,Key norm,int source,int gamma){
        check(cudaSetDevice(d));
        auto copy=[&](int section,int cc,Op op,int bytes,std::vector<int> from,std::vector<int> to){
            Key k;k.op=op;k.rows=1;k.columns=k.ld=bytes;k.cc=cc;k.align=16;
            if(mapped){
                check(cudaSetDevice(p.segments.at(section).device));
                void *view=nullptr;
                auto &b=p.buffers.at(op==Op::TransferIn?from.at(0):to.at(0));
                const bool req=b.role=="row.broadcast";
                void *base=req?request.p:reply.p;
                check(cudaHostGetDevicePointer(&view,base,0));
                host_views.emplace(int(p.ops.size()),static_cast<char*>(view)+
                                   (static_cast<char*>(b.address)-static_cast<char*>(base)));
                k.layout=Layout::MappedPacket;
            }
            return p.add(section,k,lookup(k),from,to);
        };
        const int host=p.buffer(-1,request.bytes,request.p,Dynamic::Token,"row.broadcast",true);
        if(prepost){
            // One FP32 producer with two independent destinations. All helper
            // copies use the original completion event after the whole producer.
            void *view=nullptr;
            check(cudaHostGetDevicePointer(&view,request.p,0));
            const int page=p.map_cpu(d,host,view);
            norm.layout=Layout::MappedPacket;norm.semantics=2;
            send=p.add(seg,norm,db.bind(norm),{source,gamma},{input,page});
            p.writers[host]=send;
        }else send=copy(seg,key.cc,Op::TransferOut,int(request.bytes),{input},{host});
        auto shard=[&](int part,int n,int card,int cc,int m,int x,int y){
            auto k=key;k.cc=cc;k.rows=n;k.binding_device=card;k.shards=int(sides.size())+1;
            p.add(part,k,db.bind(k),{m,x},{y});
        };
        const int local=p.buffer(d,4ull*here,output.p,Dynamic::Token,"row.owner");
        shard(seg,here,d,key.cc,weights,input,local);
        std::vector<int> incoming;
        for(auto &a:sides){
            const int device=a->lane->device;
            a->id=p.segment(device);
            auto buffer=[&](Storage &v,const char *label,bool fixed=false){
                return p.buffer(device,v.bytes,v.p,fixed?Dynamic::None:Dynamic::Token,label,fixed);
            };
            const int m=buffer(a->matrix,"row.panel",true),x=buffer(a->x,"row.x");
            const size_t offset=4ull*(a->first-here);
            const int piece=p.buffer(-1,4ull*a->rows,reply.get<float>(offset),Dynamic::Token,"row.reply",true);
            copy(a->id,a->cc,Op::TransferIn,int(request.bytes),{host},{x});
            if(direct){
                // Every GEMV writes whole FP32 rows in its own nonoverlapping
                // range. The same completion event orders the owner's gather.
                a->lane->select();
                void *page=nullptr;
                check(cudaHostGetDevicePointer(&page,reply.p,0));
                const int y=p.map_cpu(device,piece,static_cast<char*>(page)+offset);
                shard(a->id,a->rows,device,a->cc,m,x,y);
                p.writers[piece]=p.writers[y];
            }else{
                const int y=buffer(a->y,"row.y");
                shard(a->id,a->rows,device,a->cc,m,x,y);
                copy(a->id,a->cc,Op::TransferOut,int(a->y.bytes),{y},{piece});
            }
            incoming.push_back(piece);
        }
        seg=p.segment(d);
        // One DMA combines adjacent disjoint return slices. The first rows
        // already reside in the output. Expose the full set of logical views.
        if(mapped && merge_limit && here<=merge_limit){
            // Each disjoint worker view is live until the owner finishes
            // consuming the page. Keep each writer as a real predecessor.
            check(cudaSetDevice(d));
            void *page=nullptr;
            check(cudaHostGetDevicePointer(&page,reply.p,0));
            int all=p.buffer(-1,reply.bytes,reply.p,Dynamic::Token,"row.replies",true);
            reply_view=p.map_cpu(d,all,page);
            local_rows=local;
            for(int id:incoming){
                require(p.writers.at(id)>=0,"unbound GDN reply shard");
                reply_writers.push_back(p.writers.at(id));
            }
            receive=int(p.ops.size());
            return;
        }
        incoming.push_back(local);
        receive=copy(seg,key.cc,Op::TransferIn,int(reply.bytes),incoming,targets);
    }
    bool transfer(const Program &p,const Node &n,cudaStream_t stream)const{
        if(!active() || (n.key.op!=Op::TransferIn && n.key.op!=Op::TransferOut))return false;
        const int index=int(&n-p.ops.data());
        if(index<send || index>receive)return false;
        auto ptr=[&](int id){return p.buffers.at(id).address;};
        auto dst=static_cast<char*>(ptr(n.output.at(0)))+(index==receive?4ull*here:0);
        auto kind=n.key.op==Op::TransferIn?cudaMemcpyHostToDevice:cudaMemcpyDeviceToHost;
        if(mapped){
            auto *page=static_cast<uint4*>(host_views.at(index));
            const int count=n.key.columns/16,grid=div_up(count,128);
            if(kind==cudaMemcpyHostToDevice)
                row_page<true><<<grid,128,0,stream>>>(reinterpret_cast<uint4*>(dst),page,count);
            else row_page<false><<<grid,128,0,stream>>>(page,static_cast<const uint4*>(ptr(n.input.at(0))),count);
            check(cudaPeekAtLastError());
        }else check(cudaMemcpyAsync(dst,ptr(n.input.at(0)),n.key.columns,kind,stream));
        if(index==send)check(cudaEventRecordWithFlags(ready,stream,cudaEventRecordExternal));
        return true;
    }
    template<class Fn>void bind(Program &p,const Lane &main,bool capture,Fn fn){
        if(!active())return;
        auto refresh=[&](Graph &g,int seg,const Lane &l,bool publish){
            l.select();
            if(g.exec){check(cudaGraphExecDestroy(g.exec));g.exec=nullptr;}
            g.bind(p,seg,l,capture,fn,1,publish,graph_wait && publish?ready:nullptr);
        };
        refresh(lead,0,main,false);
        for(auto &a:sides)refresh(a->graph,a->id,*a->lane,true);
        main.select();
    }
    template<class Fn>void run(const Program &p,const Lane &main,bool started,Fn fn,StageTrace *trace=nullptr,bool owner_captured=false,Submit q={})const{
        if(!started)q.issue(lead,p,main,fn);
        for(auto &a:sides){
            auto &l=*a->lane;q.select(l);
            if(!a->graph.wait_in_graph)q.wait(l,ready);
            auto work=trace?trace->open(l,"projection_worker",a->rows):StageTrace::Mark{};
            q.issue(a->graph,p,l,fn);
            work.close();
            if(!a->graph.event_in_graph)q.publish(l);
        }
        q.select(main);
        if(!(owner_captured && graph_wait))for(auto &a:sides)q.wait(main,*a->lane);
    }
    void capture_arrivals(cudaStream_t stream)const{
        if(graph_wait)for(auto &a:sides)
            check(cudaStreamWaitEvent(stream,a->lane->done,cudaEventWaitExternal));
    }
    void report(std::ostream &out)const{
        if(!active())return;
        out<<"row_split mapped="<<mapped<<" post="<<prepost<<" direct="<<direct<<" auto="<<automatic<<" samples="<<pricing.samples<<" reused="<<pricing.reused
           <<" serial_us="<<pricing.serial<<" predicted_us="<<pricing.chosen<<" columns="<<columns<<" rows="<<rows<<" owner_rows="<<here
           <<" count="<<1+sides.size()<<" request_bytes="<<request.bytes
           <<" merged_delta="<<(reply_view>=0)<<" reply_bytes="<<reply.bytes<<" peers=";
        for(auto &s:sides)out<<s->lane->device<<',';
        out<<" worker_rows=";
        for(auto &s:sides)out<<s->rows<<',';
        out<<"\n";
    }
};
}} // namespace p60::text