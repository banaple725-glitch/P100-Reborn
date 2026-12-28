#pragma once
#include "p60_linear.cuh"
#include "p60_boundaries.cuh"
#include "p60_attention_plan.cuh"
#include "p60_tiled_prompt.cuh"
#include "p60_prompt_index.cuh"
#include "p60_index_stripe.cuh"
#include "p60_hc_window.cuh"
#include "p60_r14.cuh"
#include "p60_r15.cuh"
#include "p60_packed_rows.cuh"
namespace p60 {namespace hc {class HybridCheckpoint;}}
namespace p60 {namespace sparse {
struct Shape {
    int start=0,capacity=0,horizon=0;
    float theta=0;
    mrope_sections sections{};
    std::string prefix;
    size_t ranges[3]{};
    bool mapped=false;
    MixerSpec mixer()const{return {Attention::QSA,16,2,256,capacity,0.0625f};}
    CacheLayout history()const{return mixer().history();}
    size_t memory()const{return history().bytes()+(88ull<<20);}
    void parse(std::istream &in){
        require(bool(in>>start>>capacity>>theta),"sparse range");
        for(int &i:sections.v)require(bool(in>>i),"rotary split");
        require(bool(std::getline(in>>std::ws,prefix)),"sparse prefix source");
        if(prefix.rfind("@slot ",0)==0){
            std::istringstream fields(prefix.substr(6));
            for(auto &x:ranges)require(bool(fields>>x) && x>0,"QSA prefix offset");
            require(bool(std::getline(fields>>std::ws,prefix)) && start>0,"QSA snapshot source");
            mapped=true;
        }
        require(start>=0 && start<capacity && capacity<=327680 && theta>0 && std::isfinite(theta),"sparse capacity");
    }
};
static __global__ void commit_sparse(fast::SparseCursor *c,int capacity){
    c->set(int(c->cell)+1,capacity);
}
struct ProjectedToken {
    const float *qvk,*raw_k,*raw_q;
    half *post;
};
static __global__ void append_index(const float *raw,half *cache,const int64_t *position,fast::IndexLayout layout){
    const unsigned j=threadIdx.x,row=unsigned(*position);
    const unsigned r=layout.cap?row:2*row;
    const unsigned group=layout.cap?layout.cap+layout.pooled(row,j):r+1;
    cache[r*128+j]=__float2half_rn(raw[j]);
    cache[group*128+j]=__float2half_rn(0.f);
}
static __global__ void index_stripe(const float4 *q,const half *pool,const float *scales,
                                    const fast::SparseCursor *c,float *scores,unsigned length){
    unsigned end=unsigned(c->cell),valid=(end+1)/4;
    const fast::IndexSpan mask={valid,0,0xfc00u},keys={valid,3,end};
    fast::StripeIndex stripe;
    stripe.run<false>(q,pool,scales,mask,scores,keys,length,9,length);
}
class Layer {
    friend class p60::hc::HybridCheckpoint;
    const attention::IndexPlan index_plan;
    const bool complete;
    bool mapped_reply=false;
    const bool stable=std::getenv("P60_STABLE_QSA")!=nullptr;
    const bool hold_query=std::getenv("P60_HOLD_QUERY")!=nullptr;
    const int Splits;
    using Cursor=fast::SparseCursor;
    const Lane &lane;
    hc::Window &front;
    Shape shape;
    const fast::IndexLayout layout;
    int columns,position,rank_blocks=0;
    float eps;
    Storage ix_k,ix_q,ix_kn,ix_qn,kn,qn,qkv,output;
    ResidentKV history;
    Buffer &pool=history.index,&keys=history.keys,&values=history.values;
    Storage address;
    WorkspaceLayout<16> scratch;
    Storage workspace;
    Storage projected,ixquery,scale,index,scores,query,limit,rows,mask,selection,cut,hist,page,partial,meta,packed;
    Program p;
    dense::PackedRows panels;
    Graph index_graph,graph,index_writes,kv_writes;
    Program::Writes index_ops,kv_ops;
    int append=-1;
    std::vector<int> append_sources;
    void emit(const Node &n,cudaStream_t s,TilePrompt *tiles=nullptr,bool write_only=false,bool multi=false,const ProjectedToken *panel=nullptr)const{
        const auto *x=front.packed_activation();
        auto *pooled=pool.get<half>(layout.cap?size_t(layout.cap)*256:256);
        auto *c=address.get<Cursor>();
        const rope_corr_dims corr{{16.f,24.f}};
        switch(n.chosen.impl){
        case Kernel::PanelReceive:
            panels.consume(s);
            break;
        case Kernel::DenseFour:case Kernel::DenseWarp:case Kernel::DenseDuo:case Kernel::DenseStripe:
            dense::Linear::issue(p,n,s);break;
        case Kernel::SparseIndex:
            if(panel){
                append_index<<<1,128,0,s>>>(panel->raw_k,pool.get<half>(),&c->cell,layout);
                break;
            }
            sm60::project_index_pair<int64_t,2048,128><<<640,256,0,s>>>(ix_k.get<half2>(),ix_q.get<half2>(),
                reinterpret_cast<const half2*>(x),&c->cell,pool.get<half>(),ixquery.get<float>(),nullptr,layout);
            break;
        case Kernel::SparseRotateIndex:
            r27_query_key_scale<<<5,32,0,s>>>(pool.get<half>(),layout.cap?128:256,c->group,0.25f,ix_kn.get<float4>(),eps,
                c->kpos,64,0,shape.theta,1.f,0.f,1.f,corr,shape.sections,true,nullptr,pooled,&c->target,
                nullptr,panel?panel->raw_q:ixquery.get<float>(),index.get<float>(),ix_qn.get<float>(),eps,c->qpos,scale.get<float>(),
                float(1.0/std::sqrt(128.0)),layout);
            break;
        case Kernel::SparseScores:
            if(tiles && tiles->sequential_index)
                fast::ordered_index<<<div_up(columns,32),128,0,s>>>(index.get<float4>(),pooled,
                    scale.get<float>(),c,scores.get<float>(),columns,layout);
            else if(layout.cap)fast::slab_rows<4,3><<<columns/16,128,0,s>>>(index.get<float4>(),pooled,
                scale.get<float>(),c,scores.get<float>(),columns,layout);
            else if(hold_query)index_stripe<<<div_up(columns,32),128,0,s>>>(index.get<float4>(),pooled,
                scale.get<float>(),c,scores.get<float>(),columns);
            else fast::slab_rows<4,2><<<columns/16,128,0,s>>>(index.get<float4>(),pooled,
                scale.get<float>(),c,scores.get<float>(),columns,layout);
            break;
        case Kernel::SparseStable:
        case Kernel::SparseRank:{
            auto *src=scores.get<float>();auto *state=cut.get<top_k_radix_state>();auto *bins=hist.get<int>();
            int width=columns,k=512;auto *out=selection.get<int>();auto *reserve=page.get<unsigned>();
            void *args[]={&src,&state,&bins,&width,&k,&out,&reserve};
            auto fn=n.chosen.impl==Kernel::SparseStable?sm60::rank_packs<true>:sm60::rank_packs<false>;
            check(cudaLaunchCooperativeKernel((const void*)fn,rank_blocks,256,args,0,s));
            break;
        }
        case Kernel::SparseEmit:{
            const auto *base=panel?panel->qvk:(mapped_reply?panels.host_result():projected.get<float>());
            auto *kv=base+8192;
            R28Rotation q={base,query.p,512,256,qn.get<float>(),0,eps,
                64,c->qpos,shape.theta,1.f,0.f,1.f,corr,nullptr,0,false,true,true,shape.sections,nullptr};
            R28Rotation k={kv+512,keys.p,256,256,kn.get<float>(),0,eps,
                64,c->qpos,shape.theta,1.f,0.f,1.f,corr,&c->cell,512,false,true,true,shape.sections,nullptr};
            R28ActiveRows r={nullptr,complete?nullptr:selection.get<int>(),scores.get<float>(),c->tail,rows.get<int>(),mask.get<half>(),
                512,3,256*Splits,shape.capacity,limit.get<int>(),0,shape.capacity,shape.capacity,kv,values.get<half2>(),&c->cell};
            if(write_only){
                if(multi && mapped_reply && !panel)r28_rotate_heads<false,true,true,true><<<3,256,0,s>>>(q,k,r);
                else if(multi)r28_rotate_heads<false,false,true,true><<<3,256,0,s>>>(q,k,r);
                else if(mapped_reply)r28_rotate_heads<false,true,false,true><<<3,256,0,s>>>(q,k,r);
                else r28_rotate_heads<false,false,false,true><<<3,256,0,s>>>(q,k,r);
            }else if(tiles && mapped_reply && !panel)r28_rotate_heads<true,true,true><<<19+Splits,256,0,s>>>(q,k,r);
            else if(tiles)r28_rotate_heads<true,false,true><<<19+Splits,256,0,s>>>(q,k,r);
            else if(mapped_reply)r28_rotate_heads<true,true><<<19+Splits,256,0,s>>>(q,k,r);
            else r28_rotate_heads<true,false><<<19+Splits,256,0,s>>>(q,k,r);
            break;
        }
        case Kernel::SparseAttention:
            if(tiles)tiles->launch(s,rows.get<int>(),mask.get<half>(),256*Splits,query.get<float2>(),
                                   keys.get<half2>(),values.get<half2>(),shape.capacity);
            else sparse::launch<4,0>(s,query.get<float2>(),keys.get<char>(),values.get<char>(),mask.get<half>(),
                limit.get<int>(),rows.get<int>(),partial.get<float>(),meta.get<float2>(),128,0.0625f,Splits);
            break;
        case Kernel::SparseCombine:
            if(tiles){
                if(panel)combine<false,128><<<16,256,0,s>>>(tiles->values(),tiles->stats(),panel->qvk+256,
                                      panel->post,tiles->parts,c,shape.capacity);
                else if(mapped_reply)combine<true,128><<<16,256,0,s>>>(tiles->values(),tiles->stats(),panels.host_result()+256,
                                      packed.get<half>(),tiles->parts,c,shape.capacity);
                else combine<false,128><<<16,256,0,s>>>(tiles->values(),tiles->stats(),projected.get<float>(256*4),
                                      packed.get<half>(),tiles->parts,c,shape.capacity);
            }else if(mapped_reply)combine<true><<<16,256,0,s>>>(partial.get<float>(),meta.get<float2>(),panels.host_result()+256,
                                    packed.get<half>(),Splits,c,shape.capacity);
            else combine<false><<<16,256,0,s>>>(partial.get<float>(),meta.get<float2>(),projected.get<float>(256*4),
                                    packed.get<half>(),Splits,c,shape.capacity);
            break;
        case Kernel::SparseProjection:
            fast::r15_dense<4096,1,2,32,2,false><<<1024,64,0,s>>>(output.get<uint4>(),packed.get<uint4>(),
                front.branch_result(),2048);
            break;
        default:throw std::runtime_error("unbound sparse kernel");
        }
        check(cudaGetLastError());
    }
    void upload(std::istream &file,Buffer &dst,size_t bytes,size_t offset=0){
        require(bytes<=dst.bytes && offset<=dst.bytes-bytes,"sparse destination");
        std::vector<char> chunk(std::min<size_t>(bytes,8u<<20));
        while(bytes){
            const size_t take=std::min(bytes,chunk.size());
            require(bool(file.read(chunk.data(),take)),"truncated sparse weights or prefix");
            check(cudaMemcpyAsync(dst.get<char>(offset),chunk.data(),take,cudaMemcpyHostToDevice,lane.stream));
            check(cudaStreamSynchronize(lane.stream));
            bytes-=take;offset+=take;
        }
    }
public:
    Layer(const Lane &l,hc::Window &w,const Shape &config,const size_t *offsets,float epsilon,
          std::ifstream &file,const Registry &db,DecoderStreams &streams,const std::vector<Device> &work):
          index_plan(attention::IndexPlan::choose(config.capacity,config.horizon)),complete(index_plan.full),
          Splits(index_plan.parts),lane(l),front(w),shape(config),
          layout{std::getenv("P60_PACK_INDEX")?unsigned(config.capacity):0u},
          columns(index_plan.columns),position(config.start),eps(epsilon){
        lane.select();
        const int d=lane.device;
        const int cc=query_capability(d);
        int possible=0,sms=0,blocks=0;
        check(cudaDeviceGetAttribute(&possible,cudaDevAttrCooperativeLaunch,d));
        check(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,d));
        auto ranker=stable?sm60::rank_packs<true>:sm60::rank_packs<false>;
        check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,ranker,256,0));
        // The 1280-column groups are disjoint. Restrict the calibrated
        // high-context regime to nonempty groups, preserve every input
        // position and the absolute index of every tie.
        rank_blocks=index_plan.blocks;
        require((complete || (possible && sms*blocks>=rank_blocks)) && w.branch_result(),"sparse rank grid or branch unavailable");
        auto bind=[&](Storage &b,size_t bytes,const char *name,Dynamic usage=Dynamic::Token,int index=-1){
            if(usage==Dynamic::Token)
                require(b.p && b.d==d && b.bytes==bytes,"sparse token slot");
            else b.reserve(d,bytes);
            if(index>=0){file.seekg(offsets[index]);upload(file,b,bytes);}
            return p.buffer(d,bytes,b.p,usage,name,usage!=Dynamic::Token);
        };
        const int x=p.buffer(d,4096,const_cast<half*>(w.packed_activation()),Dynamic::Token,"hc.attn.packed",true);
        const int xk=bind(ix_k,128*4096,"index.k",Dynamic::None,0),xq=bind(ix_q,512*4096,"index.q",Dynamic::None,1);
        const int nk=bind(ix_kn,512,"index.kn",Dynamic::None,2),nq=bind(ix_qn,512,"index.qn",Dynamic::None,3);
        const int ak=bind(kn,1024,"qsa.kn",Dynamic::None,4),aq=bind(qn,1024,"qsa.qn",Dynamic::None,5);
        const bool split=!work.empty();
        const int m=split?-1:bind(qkv,9216*4096,"qsa.qvk",Dynamic::None);
        size_t at=0;
        if(!split)for(int i=6;i<=8;++i){
            size_t bytes=(i==6?8192:512)*4096;
            file.seekg(offsets[i]);upload(file,qkv,bytes,at);at+=bytes;
        }
        const int o=bind(output,2048*8192,"qsa.output",Dynamic::None,9);
        history.reserve(d,shape.history());
        int cache=history.bind(p,pool,"index.pool");
        // Unpublished pooled halves in a fresh slot are masked. Initialize
        // the inactive half too, for defined reads during short prompts.
        check(cudaMemsetAsync(pool.p,0,pool.bytes,lane.stream));
        if(position){
            std::ifstream in(shape.prefix,std::ios::binary);
            if(shape.mapped)in.seekg(shape.ranges[0]);
            if(layout.cap){
                constexpr unsigned chunk=16384;
                Storage packet;packet.reserve(d,std::min<size_t>(position,chunk)*512);
                for(unsigned first=0;first<unsigned(position);first+=chunk){
                    unsigned count=std::min(chunk,unsigned(position)-first);
                    upload(in,packet,size_t(count)*512);
                    fast::index_rows<true><<<(count+3)/4,128,0,lane.stream>>>(packet.get<uint4>(),pool.get<uint4>(),layout,first,count);
                    check(cudaGetLastError());
                }
                check(cudaStreamSynchronize(lane.stream));
            }else upload(in,pool,size_t(position)*history.layout.index_bytes);
            if(shape.mapped)in.seekg(shape.ranges[1]);
            upload(in,keys,size_t(position)*history.layout.key_row());
            if(shape.mapped)in.seekg(shape.ranges[2]);
            upload(in,values,size_t(position)*history.layout.value_row());
        }
        int addr=bind(address,sizeof(Cursor),"kv.cursor",Dynamic::CachePosition);
        Cursor c;c.set(position,shape.capacity);
        check(cudaMemcpyAsync(address.p,&c,sizeof(c),cudaMemcpyHostToDevice,lane.stream));
        mapped_reply=split && std::getenv("P60_MAPPED_QSA");
        // Radix bins are retired when selection is complete. The following
        // attention split consumes selected rows and never reads these bins.
        scratch.pack({mapped_reply?0u:9216u*4,2048,16,2048,4ull*columns,16384,
                4,1024ull*Splits,512ull*Splits,complete?0u:2048u,
                complete?0:sizeof(top_k_radix_state),complete?0u:(68u*256+(stable?1540u:1027u))*4,
                complete?0u:(4u+128*4)*4,16384ull*Splits,128ull*Splits,8192},{{11,13}});
        workspace.materialize(d,scratch,{&projected,&ixquery,&scale,&index,&scores,&query,
                &limit,&rows,&mask,&selection,&cut,&hist,&page,&partial,&meta,&packed});
        std::vector<int> views;
        int proj=mapped_reply?-1:bind(projected,9216*4,"qsa.projection"),xi=bind(ixquery,2048,"index.projected");
        int sc=bind(scale,16,"index.scales"),idx=bind(index,2048,"index.rotated");
        int all=bind(scores,columns*4,"index.scores"),q=bind(query,16384,"qsa.query");
        int bound=bind(limit,4,"qsa.limit"),rr=bind(rows,Splits*256*4,"qsa.rows"),flags=bind(mask,Splits*256*2,"qsa.mask");
        int picked=-1,radix=-1,bins=-1,last=-1;
        if(!complete){
            picked=bind(selection,512*4,"qsa.selected");
            radix=bind(cut,sizeof(top_k_radix_state),"qsa.radix");
            bins=bind(hist,(68*256+(stable?1540:1027))*4,"qsa.histogram");
            last=bind(page,(4+128*4)*4,"qsa.selection_page");
        }
        int parts=bind(partial,Splits*4096*4,"qsa.partial"),stats=bind(meta,Splits*16*8,"qsa.norm");
        int pack=bind(packed,8192,"qsa.gated");
        int out=p.buffer(d,8192,w.branch_result(),Dynamic::Token,"qsa.branch",true);
        if(!complete)check(cudaMemsetAsync(page.p,0,page.bytes,lane.stream));
        check(cudaStreamSynchronize(lane.stream));
        if(split){
            panels.create(streams,p,db,lane,work,w.host_page(),9216,mapped_reply?nullptr:projected.get<float>(),mapped_reply);
            panels.load(file,offsets[6],0,8192);
            panels.load(file,offsets[7],8192,512);
            panels.load(file,offsets[8],8704,512);
            lane.select();
        }
        int seg=p.segment(d);
        auto add=[&](Op op,int r,int h,std::vector<int> in,std::vector<int> out,bool dense=false){
            Key k;k.op=op;k.cc=cc;k.align=16;k.columns=k.ld=h;k.rows=r;k.layout=Layout::SparseFour;
            if(layout.cap && (op==Op::Index || (op==Op::HeadNormRotary && r==5)))
                k.layout=Layout::SparsePacked;
            k.semantics=op==Op::Route && stable?5:4;k.sum=dense?Sum::LegacyDenseF16:Sum::OrderedF32;
            k.weights=k.input=dense?Scalar::F16:Scalar::F32;
            k.output=op==Op::SigmoidGate?Scalar::F16:Scalar::F32;
            p.add(seg,k,db.bind(k),in,out);
        };
        if(!split)dense::panel(p,seg,db,cc,9216,{m,x,proj});
        add(Op::Index,640,2048,{x,xk,xq,addr},{cache,xi},true);
        add(Op::HeadNormRotary,5,128,{xi,nk,nq,cache,addr},{idx,sc,cache});
        add(Op::Index,columns,128,{idx,sc,cache,addr},{all});
        if(!complete)add(Op::Route,512,columns,{all},{picked,radix,bins,last});
        if(split){
            index_graph.bind(p,seg,lane,true,[this](const Node &n,cudaStream_t s){emit(n,s);});
            seg=p.segment(d);
            if(mapped_reply)views=panels.inputs(p,d);
            else panels.connect(p,db,seg,d,cc,proj);
        }
        attention::Window span{shape.mixer(),0,shape.capacity,Splits};
        attention::Selection select{proj,ak,aq,picked,all,rr,flags,bound,pack,std::move(views)};
        attention::Operands io{addr,q,-1,-1,stats,parts};
        io.selection=&select;
        attention::lower(p,db,cc,span,history,io,[&](attention::Step op){
            if(op.key.op==Op::KvAppend){
                append=int(p.ops.size());append_sources=select.sources();
                append_sources.insert(append_sources.end(),{ak,addr});
            }
            p.add(seg,op.key,op.code,std::move(op.in),std::move(op.out));
        });
        if(!complete)p.reuse_after(bins,parts);
        add(Op::Gemv,2048,4096,{pack,o},{out},true);
        graph.bind(p,seg,lane,true,[this](const Node &n,cudaStream_t s){emit(n,s);});
    }
    static int query_capability(int d){return p60::query({d,0,0}).cc;}
    void memory_report(std::ostream &out)const{scratch.dump(out,"sparse_workspace");}
    bool packed_index()const{return layout.cap!=0;}
    int rank_grid()const{return rank_blocks;}
    const Program &program()const{return p;}
    void project(StageTrace *clock=nullptr,Submit q={}){
        require(position<shape.capacity && (!shape.horizon || position<shape.horizon),"QSA cache is full");
        q.select(lane);
        if(panels.enabled()){
            auto ready=clock?clock->open(lane,"qsa_ready",panels.pieces()):StageTrace::Mark{};
            q.publish(lane);
            auto mark=clock?clock->open(lane,"index",panels.pieces()):StageTrace::Mark{};
            q.issue(index_graph,p,lane,[this](const Node &n,cudaStream_t s){emit(n,s);});
            mark.close();
            panels.launch(p,lane,clock,q);
            ready.close();
        }
        q.advance(position,shape.horizon?std::min(shape.capacity,shape.horizon):shape.capacity);
    }
    // Reuse the bound index, rotary, causal selection, KV and combine
    // operations. Already projected panel columns replace only GEMVs and
    // their relay. The very same device cursor is consumed by decode.
    void panel_step(const ProjectedToken &token,TilePrompt &tiles,bool mix){
        require(position<shape.capacity && (!shape.horizon || position<shape.horizon),"QSA panel capacity");
        for(const auto &op:p.ops){
            if(!mix){
                switch(op.chosen.impl){
                case Kernel::SparseIndex:case Kernel::SparseRotateIndex:case Kernel::SparseEmit:
                    emit(op,lane.stream,nullptr,true,true,&token);
                    break;
                default:break;
                }
                continue;
            }
            switch(op.chosen.impl){
            case Kernel::SparseIndex:case Kernel::SparseRotateIndex:case Kernel::SparseScores:
            case Kernel::SparseRank:case Kernel::SparseStable:case Kernel::SparseEmit:
            case Kernel::SparseAttention:case Kernel::SparseCombine:
                emit(op,lane.stream,&tiles,false,true,&token);
                break;
            default:break;
            }
        }
        if(!mix)commit_sparse<<<1,1,0,lane.stream>>>(address.get<Cursor>(),shape.capacity);
        ++position;
    }
    const Lane &cache_lane()const{return lane;}
    void prepare_writes(bool multi){
        if(panels.enabled()){
            index_ops=p.writes(index_graph.id);
            index_writes.record(lane,[&](cudaStream_t st){
                index_ops.each(p,[&](const Node &n){emit(n,st);});
            });
        }
        kv_ops=p.writes(graph.id,append,append_sources);
        kv_writes.record(lane,[&](cudaStream_t st){
            kv_ops.each(p,[&](const Node &n){emit(n,st,nullptr,true,multi);});
            commit_sparse<<<1,1,0,st>>>(address.get<Cursor>(),shape.capacity);
            check(cudaPeekAtLastError());
        });
    }
    void history_step(Submit q){
        q.select(lane);
        if(panels.enabled()){
            q.publish(lane);
            q.launch(lane,index_writes);
            panels.launch(p,lane,nullptr,q);
        }
        q.launch(lane,kv_writes);
        q.advance(position,shape.horizon?std::min(shape.capacity,shape.horizon):shape.capacity);
    }
    void report_writes(std::ostream &out)const{
        if(!kv_writes.exec)return;
        Cursor c;
        lane.select();check(cudaMemcpy(&c,address.p,sizeof(c),cudaMemcpyDeviceToHost));
        out<<"history_slice kept="<<index_ops.kept.size()+kv_ops.kept.size()
           <<" removed="<<index_ops.removed+kv_ops.removed<<" device_position="<<c.cell
           <<" host_position="<<position<<"\n";
    }
    MixerSpec mixer()const{return shape.mixer();}
    int capacity()const{return shape.capacity;}
    int encode_output(cudaStream_t q,TilePrompt *tiles=nullptr){
        return graph.append(p,lane,q,[this,tiles](const Node &n,cudaStream_t s){emit(n,s,tiles);});
    }
    void step(StageTrace *clock=nullptr,Submit q={}){
        project(clock,q);
        q.issue(graph,p,lane,[this](const Node &n,cudaStream_t s){emit(n,s);});
    }
    // Optional per-step diagnostic. This never runs inside the graph.
    // Files remain next to the requested outputs on the machine running inference.
    void observe(BoundaryTrace &dst,int layer,int step)const{
        if(!mapped_reply)
            dst.save(lane,layer,step,"linear",{{"qkv",projected.p,projected.bytes}});
        if(!complete)
            dst.save(lane,layer,step,"ranking",{{"selected",selection.p,selection.bytes},
                                                {"score",scores.p,scores.bytes}});
        dst.save(lane,layer,step,"sparse",{{"query",query.p,query.bytes},
                                         {"key",keys.get<half>(size_t(position-1)*history.layout.key_row()),history.layout.key_row()},
                                         {"index",index.p,index.bytes},
                                         {"gated",packed.p,packed.bytes},
                                         {"limit",limit.p,limit.bytes},
                                         {"rows",rows.p,rows.bytes},{"mask",mask.p,mask.bytes}});
    }
    void trace(const std::string &stem)const{
        lane.select();check(cudaStreamSynchronize(lane.stream));
        auto dump=[&](const Storage &b,const char *role){
            std::vector<char> bytes(b.bytes);
            check(cudaMemcpy(bytes.data(),b.p,b.bytes,cudaMemcpyDeviceToHost));
            std::ofstream out(stem+role,std::ios::binary);
            require(bool(out.write(bytes.data(),bytes.size())),"sparse trace output");
        };
        dump(index,"index");dump(query,"query");dump(scale,"scale");dump(rows,"rows");dump(selection,"selection");
        dump(limit,"limit");dump(scores,"scores");dump(packed,"gated");dump(mask,"mask");
    }
    void export_rows(std::ostream &out)const{
        lane.select();check(cudaStreamSynchronize(lane.stream));
        for(auto *b:{&pool,&keys,&values}){
            if(b==&pool && layout.cap && position>shape.start){
                constexpr unsigned chunk=16384;
                const unsigned n=unsigned(position-shape.start);
                Storage packet;packet.reserve(lane.device,size_t(std::min(n,chunk))*512);
                std::vector<char> buf(packet.bytes);
                for(unsigned offset=0;offset<n;offset+=chunk){
                    const unsigned count=std::min(n-offset,chunk);
                    fast::index_rows<false><<<(count+3)/4,128,0,lane.stream>>>(pool.get<uint4>(),packet.get<uint4>(),layout,shape.start+offset,count);
                    check(cudaGetLastError());
                    check(cudaMemcpyAsync(buf.data(),packet.p,count*512,cudaMemcpyDeviceToHost,lane.stream));
                    check(cudaStreamSynchronize(lane.stream));
                    require(bool(out.write(buf.data(),count*512)),"index cache export");
                }
                continue;
            }
            size_t stride=b->bytes/size_t(shape.capacity);
            std::vector<char> data((position-shape.start)*stride);
            if(!data.empty())check(cudaMemcpy(data.data(),b->get<char>(stride*shape.start),data.size(),cudaMemcpyDeviceToHost));
            require(bool(out.write(data.data(),data.size())),"sparse append output");
        }
    }
    ~Layer(){cudaSetDevice(lane.device);cudaStreamSynchronize(lane.stream);}
};
}}
