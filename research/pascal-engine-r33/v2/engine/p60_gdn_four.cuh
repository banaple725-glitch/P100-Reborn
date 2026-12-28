#pragma once
#include "p60_linear.cuh"
#include "p60_branch_plan.cuh"
#include "p60_stage_time.cuh"
#include "p60_parallel_graph.cuh"
#include "p60_gdn_chain.cuh"
#include "p60_gdn_sections.cuh"
#include "p60_normal_leaves.cuh"
#include "p60_state_stages.cuh"
#include <algorithm>
#include <memory>
namespace p60 { namespace hc {
// Four complete key stripes. Stripe d holds d+4*j (j=0..3) within
// each of the original 16-head bands. Only host pages span devices.
class FourWay {
    friend class HybridCheckpoint;
    using Data=fast::FieldMemory<4>;
    using Weights=fast::FieldWeights<4>;
    using Full=Recurrent::Model;
    using All=Recurrent::Memory;
    static constexpr size_t reply_bytes=2048*sizeof(float2);
    struct Stripe {
        Lane lane;
        Storage weights,cache,output,packet,own;
        Graph graph;
        Data *mem=nullptr;
        Weights *w=nullptr;
        const uint4 *x=nullptr,*page=nullptr;
        float *dest=nullptr;
        explicit Stripe(int d,DecoderStreams &streams):lane(d,&streams){}
        ~Stripe(){cudaSetDevice(lane.device);cudaStreamSynchronize(lane.stream);}
    };
    const EventPolicy events;
    const placement::ForkOrder front_order{"front"};
    const bool paired=std::getenv("P60_STATE_PAIR")!=nullptr;
    const bool grouped=std::getenv("P60_GDN_COLUMNS")!=nullptr;
    // The graph and its private rollback image keep physical state.
    // Import/export is the only boundary where the file layout is used.
    template<bool Import>void transpose_state(Data &x)const{
        static_assert(sizeof(x.state)%(8*128*sizeof(float))==0);
        auto *ptr=reinterpret_cast<char*>(x.state);
        if(paired)fast::StateVectors<8,true>::reorder<Import>(ptr,sizeof(x.state));
        else fast::StateVectors<8,false>::reorder<Import>(ptr,sizeof(x.state));
    }
    const Lane &owner;
    Window &front;
    Storage replies;
    const float2 *mapped=nullptr;
    std::unique_ptr<Stripe> g[4];
    Graph join;
    ParallelGraph stripes;
    float eps,factor;
    static void section(int d,void *local,const void *global,size_t unit,int bands){
        for(int i=0;i<bands*4;++i)
            std::memcpy(static_cast<char*>(local)+unit*i,static_cast<const char*>(global)+unit*(4*i+d),unit);
    }
    static void append(int d,void *global,const void *local,size_t unit,int bands){
        for(int i=0;i<bands*4;++i)
            std::memcpy(static_cast<char*>(global)+unit*(4*i+d),static_cast<const char*>(local)+unit*i,unit);
    }
    void emit(Stripe &b,const Node &op,cudaStream_t s)const{
        const auto *w=reinterpret_cast<const uint4*>(b.w->matrix);
        switch(op.chosen.impl){
        case Kernel::SectionRead:
            tree::request<1><<<128,128,0,s>>>(b.page,reinterpret_cast<uint4*>(b.mem->packed),w);
            break;
        case Kernel::DenseFour:case Kernel::DenseWarp:case Kernel::DenseDuo:case Kernel::DenseStripe:
            dense::Linear::issue(p,op,s);break;
        case Kernel::StatePrefix:
            fast::project_before_state<<<516,128,0,s>>>(w,b.x,b.mem->y);break;
        case Kernel::StateTail:
            if(op.key.semantics==18){
                if(op.key.layout==Layout::GdnPair)fast::window_state<16,true,8,2,true><<<320,64,0,s>>>(b.mem,b.w,eps/128.f,factor,factor);
                else if(grouped)fast::window_state<16,true,8,2><<<320,64,0,s>>>(b.mem,b.w,eps/128.f,factor,factor);
                else fast::window_state<16,true,1,2><<<320,64,0,s>>>(b.mem,b.w,eps/128.f,factor,factor);
            }else{
                if(op.key.layout==Layout::GdnPair)fast::window_state<16,true,8,1,true><<<576,64,0,s>>>(b.mem,b.w,eps/128.f,factor,factor);
                else if(grouped)fast::window_state<16,true,8,1><<<576,64,0,s>>>(b.mem,b.w,eps/128.f,factor,factor);
                else fast::window_state<16,true,1,1><<<576,64,0,s>>>(b.mem,b.w,eps/128.f,factor,factor);
            }
            break;
        case Kernel::StageState:
            if(op.key.layout==Layout::GdnPair)fast::stage_state<true><<<64,192,0,s>>>(b.mem,b.w,eps/128.f,factor,factor);
            else fast::stage_state<false><<<64,192,0,s>>>(b.mem,b.w,eps/128.f,factor,factor);
            break;
        case Kernel::SectionPair:
            fast::window_state<16,true,8,0,true><<<64,64,0,s>>>(b.mem,b.w,eps/128.f,factor,factor);
            break;
        case Kernel::SectionColumns:
            fast::window_state<16,true,8><<<64,64,0,s>>>(b.mem,b.w,eps/128.f,factor,factor);
            break;
        case Kernel::SectionState:
            fast::window_state<16,true><<<64,64,0,s>>>(b.mem,b.w,eps/128.f,factor,factor);
            break;
        case Kernel::NormLeaves:
            fast::normal_leaves<16><<<129,256,0,s>>>(b.mem,b.w,b.packet.get<half2>(),eps,b.output.get<uint4>(),b.dest);
            break;
        case Kernel::SectionCommit:
            fast::commit_out<<<16,32,0,s>>>(b.mem,b.w,b.packet.get<half2>(),eps);
            break;
        case Kernel::RemoteLeaves:
            tree::short_rows<8,0,false><<<256,128,0,s>>>(b.output.get<uint4>(),b.packet.get<uint4>(),b.dest);
            break;
        case Kernel::SectionLeaves:
            tree::short_rows<4,0,false><<<512,64,0,s>>>(b.output.get<uint4>(),b.packet.get<uint4>(),b.dest);
            break;
        case Kernel::SectionJoin:
            tree::collect<<<16,128,0,s>>>(b.own.get<float2>(),mapped,front.branch_result());
            break;
        default:throw std::runtime_error("invalid four-way GDN segment");
        }
        check(cudaGetLastError());
    }
public:
    Program p;
    bool uses(int device) const {
        for(const auto &part:g)if(part->lane.device==device)return true;
        return false;
    }
    FourWay(DecoderStreams &streams,const Lane &l,Window &window,const Full &full,const half *output,
            float epsilon,const Registry &db,const void *initial,const std::vector<Device> &devices):
            owner(l),front(window),eps(epsilon),factor(float(1.0/std::sqrt(128.0))){
        require(devices.size()>=4 && devices[0].id==l.device && window.host_page() &&
                window.branch_result() && output,"unbound four-way GDN");
        require(!paired || grouped,"paired state requires grouped columns");
        // Prefer short measured round trips. Keep the position of ordinal
        // zero fixed; permutation of workers never changes the reduction.
        auto order=devices;
        if(!placement::prioritize("front"))std::stable_sort(order.begin()+1,order.end(),[](const Device &a,const Device &b){
            return a.host_p90+a.host_median < b.host_p90+b.host_median;
        });
        replies.reserve(-1,3*reply_bytes,true);
        auto *host=const_cast<half*>(window.host_page());
        int request=p.buffer(-1,4096,host,Dynamic::Token,"hc.published.cpu",true);
        int response[3],local=-1;
        std::vector<int> done;
        std::vector<ParallelGraph::Slice> segments;
        const bool compose=std::getenv("P60_DEVICE_GRAPH")!=nullptr;
        auto mat=std::make_unique<Weights>();
        auto cols=std::make_unique<half[]>(2048*1024);
        auto snapshot=std::make_unique<Data>();
        for(int i=0;i<4;++i){
            int d=order[i].id;
            require(order[i].cc==60,"four-way GDN requires sm60");
            g[i]=std::make_unique<Stripe>(d,streams);
            auto &b=*g[i];
            section(i,mat->matrix,full.matrix,128*4096,6);
            section(i,mat->matrix+3072*2048,full.matrix+12288*2048,4096,4);
            section(i,mat->conv,full.conv,128*16,4);
            section(i,mat->bias,full.bias,4,2);
            section(i,mat->alpha,full.alpha,4,2);
            std::memcpy(mat->scale,full.scale,sizeof(mat->scale));
            section(i,cols.get(),output,128*2,2048*2);
            b.weights.reserve(d,sizeof(Weights));b.w=b.weights.get<Weights>();
            b.cache.reserve(d,sizeof(Data));b.mem=b.cache.get<Data>();
            b.output.reserve(d,2048*1024*2);
            b.packet.reserve(d,8192);
            b.weights.put(mat.get(),sizeof(Weights));
            b.output.put(cols.get(),b.output.bytes);
            if(initial){
                section(i,snapshot->history,initial,128*3*4,4);
                section(i,snapshot->state,static_cast<const char*>(initial)+offsetof(All,state),128*128*4,2);
                if(grouped)transpose_state<true>(*snapshot);
                b.cache.put(snapshot.get(),offsetof(Data,y));
            }else check(cudaMemsetAsync(b.mem,0,offsetof(Data,y),b.lane.stream));
            check(cudaStreamSynchronize(b.lane.stream));
            int seg=p.segment(d);
            const char *tail=std::getenv("P60_DELAY_Z");
            const int late=(tail && i)?std::atoi(tail):0;
            require(late>=0 && late<=2,"delayed gate projection");
            auto add=[&](Op op,int rows,int columns,std::vector<int> in,std::vector<int> out,int mode=0){
                Key k;k.op=op;k.cc=order[i].cc;k.shards=4;k.align=16;k.rows=rows;k.columns=k.ld=columns;
                k.layout=grouped && op==Op::Recur?(paired?Layout::GdnPair:Layout::GdnColumns):Layout::GdnSections;
                k.semantics=16+mode;
                k.input=k.weights=op==Op::Gemv || op==Op::TransferIn?Scalar::F16:Scalar::F32;
                k.sum=op==Op::Gemv?Sum::LegacyDenseF16:Sum::OrderedF32;
                k.output=op==Op::TransferIn || op==Op::DeltaNormGate?Scalar::F16:Scalar::F32;
                if(op==Op::DeltaProject){k.weights=Scalar::F16;k.sum=Sum::LegacyDenseF16;}
                return p.add(seg,k,db.bind(k),in,out);
            };
            int w=p.buffer(d,sizeof(b.w->matrix),b.w->matrix,Dynamic::None,"gdn.weights",true);
            int norms=p.buffer(d,offsetof(Weights,matrix),b.w,Dynamic::None,"gdn.taps",true);
            int input,leaf;
            if(i){
                void *a=nullptr,*r=nullptr;
                check(cudaHostGetDevicePointer(&a,host,0));
                check(cudaHostGetDevicePointer(&r,replies.p,0));
                b.page=static_cast<const uint4*>(a);
                b.x=reinterpret_cast<const uint4*>(b.mem->packed);
                b.dest=static_cast<float*>(r)+(i-1)*4096;
                int page=p.map_cpu(d,request,a);
                input=p.buffer(d,4096,b.mem->packed,Dynamic::Token,"gdn.received");
                response[i-1]=p.buffer(-1,reply_bytes,replies.get<char>((i-1)*reply_bytes),Dynamic::Token,"gdn.partial.cpu",true);
                leaf=p.map_cpu(d,response[i-1],b.dest);
                add(Op::TransferIn,1,2048,{page,w},{input});
            }else{
                b.x=reinterpret_cast<const uint4*>(window.packed_activation());
                input=p.buffer(d,4096,const_cast<uint4*>(b.x),Dynamic::Token,"hc.local",true);
                b.own.reserve(d,reply_bytes);
                b.dest=b.own.get<float>();
                local=leaf=p.buffer(d,reply_bytes,b.dest,Dynamic::Token,"gdn.local.partial");
            }
            int y=p.buffer(d,sizeof(b.mem->y),b.mem->y,Dynamic::Token,"gdn.projected");
            int h=p.buffer(d,sizeof(b.mem->history),b.mem->history,Dynamic::History,"gdn.history",true);
            int state=p.buffer(d,sizeof(b.mem->state),b.mem->state,Dynamic::History,"gdn.state",true);
            int attn=p.buffer(d,sizeof(b.mem->attention),b.mem->attention,Dynamic::Token,"gdn.attention");
            int pack=p.buffer(d,b.packet.bytes,b.packet.p,Dynamic::Token,"gdn.gated");
            int o=p.buffer(d,b.output.bytes,b.output.p,Dynamic::None,"gdn.output",true);
            if(late){
                // The packed vector and matrix are still live for the Z
                // interval. Both producers write disjoint rows in y.
                add(Op::Gemv,2064,2048,{w,input},{y},1);
                add(Op::Recur,1024,128,{y,norms,h,state,w,input},{attn,h,state,y},late);
            }else{
                dense::panel(p,seg,db,order[i].cc,3088,{w,input,y});
                const bool staged=grouped && std::getenv("P60_STAGE_STATE");
                add(Op::Recur,1024,128,{y,norms,h,state},{attn,h,state},staged?3:0);
            }
            if(std::getenv("P60_NORM_LEAVES"))
                done.push_back(add(Op::DeltaProject,2048,1024,{attn,y,norms,h,o},{pack,h,leaf}));
            else{
                add(Op::DeltaNormGate,8,128,{attn,y,norms,h},{pack,h});
                done.push_back(add(Op::Gemv,2048,1024,{pack,o},{leaf},i && std::getenv("P60_REPLY_EIGHT")?8:0));
            }
            if(compose)segments.push_back({&b.lane,seg,{}});
            else b.graph.bind(p,seg,b.lane,true,[&](const Node &n,cudaStream_t s){emit(b,n,s);},1,i!=0,i?events.ready(g[0]->lane):nullptr);
        }
        l.select();
        if(compose){
            stripes.compose(l,p,segments,[&](const Node &n,cudaStream_t stream){emit(*g[n.segment],n,stream);});
            for(int i=0;i<4;++i){
                p.segments[i].captured=true;
                p.segments[i].joined_to=i?0:-1;
            }
        }
        void *reply=nullptr;check(cudaHostGetDevicePointer(&reply,replies.p,0));mapped=static_cast<float2*>(reply);
        int seg=p.segment(l.device);
        std::vector<int> args{local};
        for(int i=0;i<3;++i)args.push_back(p.map_cpu(l.device,response[i],static_cast<float2*>(reply)+i*2048));
        int result=p.buffer(l.device,8192,window.branch_result(),Dynamic::Token,"hc.attn.projection",true);
        Key k;k.op=Op::Join;k.cc=devices[0].cc;k.shards=4;k.align=16;k.rows=2048;k.columns=k.ld=8;
        k.input=k.weights=k.output=Scalar::F32;k.sum=Sum::OrderedF32;k.layout=Layout::GdnSections;k.semantics=16;
        p.add(seg,k,db.bind(k),args,{result},-1,done);
        join.bind(p,seg,l,true,[&](const Node &n,cudaStream_t s){emit(*g[0],n,s);});
    }
    // At the previous HC handoff, the complete activation is already
    // published. The helpers still wait for the same per-layer lane event.
    int encode_local(cudaStream_t stream){
        auto &b=*g[0];
        if(front_order.last || !b.graph.exec || stream!=b.lane.stream)return 0;
        check(cudaEventRecordWithFlags(b.lane.done,stream,cudaEventRecordExternal));
        return b.graph.append(p,b.lane,stream,[&](const Node &n,cudaStream_t s){emit(b,n,s);});
    }
    void project(StageTrace *clock=nullptr,bool issued=false,Submit q={}){
        if(stripes.active()){
            require(!issued,"duplicate local stripe");
            auto mark=clock?clock->open(owner,"gdn_projections",4):StageTrace::Mark{};
            stripes.issue(owner,q);
            mark.close();
            return;
        }
        auto &main=*g[0];
        q.select(owner);
        auto ready=clock?clock->open(owner,"gdn_ready",4):StageTrace::Mark{};
        auto launch=[&](int i){
            auto &b=*g[i];
            auto mark=clock?clock->open(b.lane,i?"gdn_remote":"gdn_local",4):StageTrace::Mark{};
            q.issue(b.graph,p,b.lane,[&](const Node &n,cudaStream_t s){emit(b,n,s);});
            mark.close();
        };
        q.fork(front_order,main.lane,3,true,issued,[&](){launch(0);},
            [&](int i){return std::make_pair(&g[i+1]->lane,&g[i+1]->graph);},[&](int i){launch(i+1);});
        for(int i=1;i<4;++i)q.wait(owner,g[i]->lane);
        ready.close();
    }
    int encode_join(cudaStream_t q){
        return join.append(p,owner,q,[&](const Node &n,cudaStream_t s){emit(*g[0],n,s);});
    }
    void step(StageTrace *clock=nullptr,Submit q={}){
        project(clock,false,q);
        q.issue(join,p,owner,[&](const Node &n,cudaStream_t s){emit(*g[0],n,s);});
    }
    void report(std::ostream &out)const{
        if(stripes.active())stripes.report(out,"projection_graph");
        else if(front_order.last)out<<"branch_policy front_last=1 remote=3\n";
        if(placement::prioritize("front"))out<<"branch_order front="<<g[1]->lane.device<<","<<g[2]->lane.device<<","<<g[3]->lane.device<<"\n";
    }
    int columns()const{return grouped?8:1;}
    int vector_bytes()const{return paired?16:8;}
    // Inverse of export_state. Decode may use grouped or paired columns;
    // the time-major panel always commits a canonical, complete state.
    void import_state(const void *src,size_t bytes){
        require(src && bytes==Recurrent::StateBytes,"GDN state import size");
        auto fragment=std::make_unique<Data>();
        for(int i=0;i<4;++i){
            auto &b=*g[i];b.lane.select();
            section(i,fragment->history,src,128*3*4,4);
            section(i,fragment->state,static_cast<const char*>(src)+offsetof(All,state),128*128*4,2);
            if(grouped)transpose_state<true>(*fragment);
            check(cudaMemcpyAsync(b.mem,fragment.get(),offsetof(Data,y),cudaMemcpyHostToDevice,b.lane.stream));
            check(cudaStreamSynchronize(b.lane.stream));
        }
    }
    void export_state(void *dst,size_t bytes)const{
        require(dst && bytes==Recurrent::StateBytes,"GDN state export size");
        auto fragment=std::make_unique<Data>();
        for(int i=0;i<4;++i){
            auto &b=*g[i];b.lane.select();
            check(cudaMemcpyAsync(fragment.get(),b.mem,offsetof(Data,y),cudaMemcpyDeviceToHost,b.lane.stream));
            check(cudaStreamSynchronize(b.lane.stream));
            if(grouped)transpose_state<false>(*fragment);
            append(i,dst,fragment->history,128*3*4,4);
            append(i,static_cast<char*>(dst)+offsetof(All,state),fragment->state,128*128*4,2);
        }
    }
    ~FourWay(){cudaSetDevice(owner.device);cudaStreamSynchronize(owner.stream);}
};
}}