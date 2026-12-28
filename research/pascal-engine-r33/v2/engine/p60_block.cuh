#pragma once
#include "p60_linear.cuh"
#include "p60_residual.cuh"
#include "p60_attention_plan.cuh"
#include "p60_executor.cuh"
#include "p60_gqa_front.cuh"
#include "p60_gdn_front.cuh"
namespace p60 {
// A single pre-norm decoder block after model-specific Q/K/V projection and
// position encoding. This path deliberately has no assumption about QSA,
// multi-channel residuals, or a particular checkpoint's routing distribution.
namespace detail {
struct Length {
    const int *position;
    __device__ __forceinline__ operator int()const{return *position+1;}
};
static __global__ void cache_pair(AttentionIO io,const int *position,int cols){
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<cols){
        size_t off=size_t(*position)*cols+i;
        io.keys[off]=__float2half_rn(io.k[i]);
        io.values[off]=__float2half_rn(io.v[i]);
    }
}
static __global__ void causal_scores(MixerSpec m,AttentionIO a,Length len){
    const int n=len,z=blockIdx.y,group=z/(m.heads/m.kv_heads);
    for(int64_t t=blockIdx.x*4+threadIdx.x/32;t<n;t+=gridDim.x*4){
        const float val=kernels::dot(a.keys+(size_t(t)*m.kv_heads+group)*m.dim,a.q+z*m.dim,m.dim);
        if(!(threadIdx.x&31))a.scores[size_t(z)*m.length+t]=__fmul_rn(val,m.scale);
    }
}
static __global__ void commit_position(int *position){++*position;}
static __global__ void finish_block(const float *branch,const float *input,float *out,int n,int *position){
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)out[i]=__fadd_rn(input[i],branch[i]);
    if(!i)*position+=1;
}
// Export the exact expert graph including CPU views, edges and eager fallback.
// The live implementation remains the bound ExpertExecutor on its own streams.
inline int include_experts(Program &p,const ExpertExecutor &ex,int norm){
    const auto &src=ex.program();
    const int first=int(p.ops.size());
    int output=-1;
    std::vector<int> map;
    for(const auto &b:src.buffers){
        int i;
        if(b.device==ex.origin_lane().device && b.address==ex.x() && b.bytes==ex.spec().page())i=norm;
        else i=p.buffer(b.device,b.bytes,b.address,b.dynamic,b.role,b.persistent);
        if(b.pinned_view>=0)p.buffers[i].pinned_view=map.at(b.pinned_view);
        if(b.device==ex.origin_lane().device && b.address==ex.y() && b.bytes==ex.spec().page())output=i;
        map.push_back(i);
    }
    for(const auto &g:src.segments){
        int group=p.segment(g.device);
        p.segments[group].captured=g.captured;
        for(int i=g.first;i<g.end;i++){
            const auto &node=src.ops[i];
            auto input=node.input,out=node.output,prev=node.dependencies;
            for(int &j:input)j=map.at(j);
            for(int &j:out)j=map.at(j);
            for(int &j:prev)j+=first;
            p.add(group,node.key,node.chosen,input,out,node.bank,prev,node.capturable);
        }
    }
    require(output>=0 && p.writers[output]>=0,"missing expert output");
    return output;
}
} // namespace detail

struct BlockInput {
    float *q,*k,*v,*residual;
    float *log_decay=nullptr,*beta=nullptr;
};
struct BlockWeights {
    const half *output;        // [hidden, mixer width], host row-major
    const float *ffn_norm;    // [hidden], host FP32
    float eps;
};
class DecoderBlock {
    friend struct TextSpan;
    friend class DecoderCheckpoint;
    ExpertExecutor &ex;
    const Lane &main;
    MixerSpec m;
    int d,h,width,kv,pos=0,score_blocks=0;
    float eps;
    bool recurrent;
    float *residual_input=nullptr;
    ResidentKV history;
    WorkspaceLayout<11> scratch;
    Storage workspace;
    Storage q,k,v,skip,log_decay,beta,scores,state,position,projection,gamma,
            mixed,projected,updated,result;
    AttentionIO io{};
    StateIO rec{};
    Program sequence;
    GqaFront text_gqa;
    GdnFront text_gdn;
    int first_expert=0,first_segment=0;
    const bool joined=std::getenv("P60_JOIN_GRAPHS")!=nullptr;
    Graph front,back,after_rows,state_only;
    Program::Writes prefix_ops;
    void prepare_writes(){
        if(state_only.exec)return;
        prefix_ops=sequence.writes(front.id);
        state_only.record(main,[&](cudaStream_t s){
            prefix_ops.each(sequence,[&](const Node &op){emit(op,s);});
            // The ordinary epilogue advances both the device cursor and
            // the residual. A dead residual never makes its cursor dead.
            detail::commit_position<<<1,1,0,s>>>(position.get<int>());
            check(cudaPeekAtLastError());
        });
    }
    void report_writes(std::ostream &out)const{
        if(!state_only.exec)return;
        main.select();
        int cell=-1;
        check(cudaMemcpy(&cell,position.p,sizeof(cell),cudaMemcpyDeviceToHost));
        out<<"history_slice kept="<<prefix_ops.kept.size()<<" removed="<<prefix_ops.removed
           <<" device_position="<<cell<<" host_position="<<pos<<"\n";
    }
    text::RowTeam team;
    bool linked_owner=false;
    int alloc(Storage &mem,size_t bytes,Dynamic dyn,const char *name,bool keep=false){
        if(dyn==Dynamic::Token)require(mem.d==d && mem.bytes==bytes && mem.p,"decoder token slot");
        else mem.reserve(d,bytes);
        return sequence.buffer(d,bytes,mem.p,dyn,name,keep);
    }
    Key key(Op op,int cols,int rows)const{
        Key a;a.cc=ex.origin_cc();a.op=op;a.columns=a.ld=cols;a.rows=rows;a.align=16;
        if(op==Op::Residual || op==Op::Norm || op==Op::ResidualNorm)a.weights=Scalar::F32;
        return a;
    }
    void emit(const Node &op,cudaStream_t s)const{
        if(joined && op.segment>=first_segment && op.segment<first_segment+int(ex.p.segments.size())){
            // The export remaps buffer ids; the executor expects its own ids.
            const int index=int(&op-sequence.ops.data())-first_expert;
            ex.emit(ex.p.ops.at(index),s);
            return;
        }
        if(team.transfer(sequence,op,s))return;
        if(text_gqa.issue(op,sequence,s) || text_gdn.issue(op,sequence,s)){
            if(op.chosen.impl==Kernel::RmsPage)check(cudaEventRecordWithFlags(team.ready,s,cudaEventRecordExternal));
            return;
        }
        const int *index=position.get<int>();
        switch(op.key.op){
            case Op::KvAppend:
                if(op.chosen.impl==Kernel::NormalizedKV){
                    const auto *x=static_cast<const float*>(sequence.buffers[op.input[1]].address);
                    const auto *scale=static_cast<const float*>(sequence.buffers[op.input[2]].address);
                    text::qk<true><<<m.kv_heads,op.chosen.threads,0,s>>>(text_gqa.shape,index,x,scale,
                        k.get<float>(),false,io.v,io.keys,io.values);
                }else detail::cache_pair<<<div_up(kv,128),128,0,s>>>(io,index,kv);
                break;
            case Op::Attention:{
                detail::Length length{index};
                detail::causal_scores<<<dim3(score_blocks,m.heads),128,0,s>>>(m,io,length);
                kernels::weight<<<m.heads,256,0,s>>>(m,io,length);
                kernels::value<<<m.heads,256,0,s>>>(m,io,length);break;}
            case Op::Recur:
                kernels::delta_step(m,rec,s);break;
            case Op::Gemv:
                dense::Linear::issue(sequence,op,s);break;
            case Op::ResidualNorm:{
                norms::Operands args{updated.get<float>(),ex.x(),projected.get<float>(),residual_input,gamma.get<float>()};
                args.epsilon=eps;
                norms::launch(op.key,op.chosen,args,s);
                break;
            }
            case Op::Residual:
                if(op.key.semantics==1)detail::finish_block<<<div_up(h,128),128,0,s>>>(
                    ex.y(),updated.get<float>(),result.get<float>(),h,position.get<int>());
                else residual(projected.get<float>(),residual_input,updated.get<float>(),h,s);
                break;
            case Op::Norm:normalize(updated.get<float>(),gamma.get<float>(),ex.x(),h,eps,s);break;
            default:throw std::logic_error("unbound decoder node");
        }
        check(cudaPeekAtLastError());
    }
    void build(BlockWeights w,const Registry &registry,bool capture,FileBank *file,const TextAttention *project,const TextRecurrent *recur){
        auto &p=sequence;
        int pre=p.segment(d);
        team.reserve(ex.physical,ex.placement(),d,ex.stream_pool);
        require(!recur || (!project && recurrent && file && file->spec().hidden==h &&
                m.heads==recur->heads && m.kv_heads==recur->keys &&
                m.length==recur->capacity && m.scale==recur->mixer().scale && eps==recur->eps),
                "recurrent input descriptor");
        auto add=[&](const Key &k,std::vector<int> in,std::vector<int> out){
            return p.add(pre,k,registry.bind(k),std::move(in),std::move(out));
        };
        const bool stack=project && std::getenv("P60_STACK_PROJECTIONS");
        // The residual only starts after the projection has finished
        // reading the mixer. Decoder inputs and the final output remain
        // addressable separately, including for stacked QKV front ends.
        const size_t values=stack?4ull*(size_t(project->query_extent())+2ull*kv):
                               4ull*(recurrent?width:kv);
        scratch.pack({4ull*(recurrent?kv:width),4ull*kv,values,residual_input?0ull:h*4ull,
                4ull*width,recurrent?m.heads*4ull:0ull,recurrent?m.heads*4ull:0ull,
                recurrent?0ull:m.workspace(),4ull*h,4ull*h,4ull*h},{{4,9}});
        workspace.materialize(d,scratch,{&q,&k,&v,&skip,&mixed,&log_decay,&beta,&scores,&projected,&updated,&result});
        const int cursor=alloc(position,4,Dynamic::CachePosition,"cache.position",true);
        position.put(&pos,4);
        const int qid=alloc(q,size_t(recurrent?kv:width)*4,Dynamic::Token,"query",true);
        const int kid=alloc(k,kv*4ull,Dynamic::Token,"key",true);
        const int vid=stack?p.buffer(d,kv*4ull,v.p,Dynamic::Token,"value",true):
                            alloc(v,size_t(recurrent?width:kv)*4,Dynamic::Token,"value",true);
        const int sid=residual_input?p.buffer(d,h*4ull,residual_input,Dynamic::Token,"residual.prior",true):
                         alloc(skip,h*4ull,Dynamic::Token,"residual.in",true);
        if(!residual_input)residual_input=skip.get<float>();
        const int y=alloc(mixed,4ull*width,Dynamic::Token,"mixer.out");
        if(project){
            require(file && m.type==project->pattern() && project->dim==m.dim && project->heads==m.heads &&
                    project->kv_heads==m.kv_heads && project->capacity==m.length && project->scale==m.scale &&
                    project->eps==eps && file->spec().hidden==h,"attention input descriptor");
            text_gqa.prepare(sequence,registry,team,pre,d,ex.origin_cc(),h,*project,*file,cursor,sid,qid,kid,vid,stack?&v:nullptr);
        }
        const auto mix=m.shape(ex.origin_cc());
        if(recurrent){
            const int g=alloc(log_decay,m.heads*4ull,Dynamic::Token,"log_decay",true);
            const int b=alloc(beta,m.heads*4ull,Dynamic::Token,"beta",true);
            if(recur)text_gdn.prepare(p,registry,team,pre,d,ex.origin_cc(),h,*recur,*file,main.stream,
                                      sid,qid,kid,vid,g,b);
            const int prior=alloc(state,4ull*m.heads*m.dim*m.dim,Dynamic::History,"state",true);
            check(cudaMemsetAsync(state.p,0,state.bytes,main.stream));
            rec={q.get<float2>(),k.get<float2>(),v.get<float>(),log_decay.get<float>(),beta.get<float>(),
                 state.get<float2>(),state.get<float2>(),mixed.get<float>()};
            add(mix,{qid,kid,vid,g,b,prior},{prior,y});
        }else{
            history.reserve(d,m.history());
            const int tmp=alloc(scores,m.workspace(),Dynamic::Token,"scores");
            io={q.get<float>(),k.get<float>(),v.get<float>(),history.keys.get<half>(),history.values.get<half>(),
                scores.get<float>(),mixed.get<float>(),scores.bytes};
            attention::Window causal{m,0,m.length,1};
            attention::Operands args{cursor,qid,kid,vid,y,tmp,-1,-1,text_gqa.cache_input,text_gqa.cache_scale};
            attention::lower(p,registry,ex.origin_cc(),causal,history,args,[&](attention::Step node){
                p.add(pre,node.key,node.code,std::move(node.in),std::move(node.out));
            });
        }
        const int matrix=alloc(projection,2ull*width*h,Dynamic::None,"out_projection",true);
        const int scale=alloc(gamma,4ull*h,Dynamic::None,"ffn_norm",true);
        projection.put(w.output,projection.bytes);gamma.put(w.ffn_norm,gamma.bytes);
        const int out=alloc(projected,4ull*h,Dynamic::Token,"out_projection.y");
        const int r=alloc(updated,4ull*h,Dynamic::Token,"residual.after_mixer");
        const int normalized=p.buffer(d,h*4ull,ex.x(),Dynamic::Token,"expert_input");
        const int gated=project?text_gqa.apply(sequence,d,ex.origin_cc(),registry,y):
            recur?text_gdn.apply(sequence,d,ex.origin_cc(),registry,y):y;
        dense::Linear::bind(p,key(Op::Gemv,width,h),{matrix,gated,out}).add(p,pre,registry);
        auto sum=key(Op::Residual,h,1);
        const auto fused=norms::Pair::compile(registry,sum);
        if(fused){
            fused.add(p,pre,{out,sid,scale},{r,normalized});
        }else{
            add(sum,{out,sid},{r});
            add(key(Op::Norm,h,1),{r,scale},{normalized});
        }
        p.reuse_after(y,r);
        auto launch=[this](const Node &n,cudaStream_t s){emit(n,s);};
        first_expert=int(sequence.ops.size());first_segment=int(sequence.segments.size());
        const int ff=detail::include_experts(p,ex,normalized);
        const int post=p.segment(d);
        const int final=alloc(result,4ull*h,Dynamic::Token,"residual.out",true);
        sum.semantics=1;
        p.add(post,sum,lookup(sum),{r,ff,cursor},{final,cursor});
        if(joined){
            require(ex.route.id==0 && ex.finish.id+1==int(ex.p.segments.size()) &&
                    pre+1==first_segment && post-1==first_segment+ex.finish.id,
                    "expert dispatch boundaries changed");
        }
        // Same stream only. Finish each request copy before releasing workers.
        team.bind(sequence,main,capture,launch);
        front.bind(sequence,pre,main,capture,launch,joined?2:1);
        back.bind(sequence,post-int(joined),main,capture,launch,joined?2:1);
    }
public:
    // The caller owns ex for the lifetime of this block. Its stream is also
    // the input/output stream; all auxiliary streams remain event-ordered.
    DecoderBlock(ExpertExecutor &experts,MixerSpec spec,BlockWeights w,const Registry &reg,bool graphs=true,
                 FileBank *file=nullptr,const TextAttention *project=nullptr,const TextRecurrent *recur=nullptr,float *bound_input=nullptr,
                 size_t request_positions=0):
        ex(experts),main(ex.origin_lane()),m(spec),d(main.device),h(ex.spec().hidden),
        width(0),kv(0),eps(w.eps),recurrent(spec.type==Attention::GDN){
        residual_input=bound_input;
        m.validate();
        require(m.heads<=65535 && w.output && w.ffn_norm && std::isfinite(eps) && eps>0,"block dimensions");
        // The grid-stride loop reads the live position, scores every
        // valid key, and retains the complete allocated KV pitch. Only
        // omit excess CTA waves that cannot do work in this request.
        if(!recurrent){
            const int horizon=request_positions?int(std::min(request_positions,size_t(m.length))):m.length;
            score_blocks=std::min(1024,1+(horizon-1)/4);
        }
        width=m.heads*m.dim;kv=m.kv_heads*m.dim;
        require(uint64_t(width)*h<=INT_MAX && m.length<=INT_MAX-256,"projection or context");
        main.select();
        build(w,reg,graphs,file,project,recur);
    }
    int score_grid()const{return score_blocks;}
    DecoderBlock(const DecoderBlock&)=delete;DecoderBlock&operator=(const DecoderBlock&)=delete;
    const Program &program()const{return sequence;}
    // Calibration may change the selected expert kernels and their captured graphs;
    // indices and addresses are stable across a kernel rebind.
    void refresh_expert_choices(){
        const auto &live=ex.program();
        for(size_t j=0;j<live.ops.size();++j)sequence.ops.at(first_expert+j).chosen=live.ops[j].chosen;
        for(size_t j=0;j<live.segments.size();++j){
            if(joined && (j==0 || j+1==live.segments.size()))continue;
            sequence.segments.at(first_segment+j).captured=live.segments[j].captured;
        }
    }
    // Called after completion of a real first step. A tuning probe has a
    // private destination and cannot change state, history or the KV cursor.
    template<class Resolve>bool select_front(Resolve choose){
        require(pos==1,"projection tuning requires the first live activation");
        main.select();
        bool changed=false;
        for(int i=0;i<first_expert;++i){
            auto &n=sequence.ops.at(i);
            if(n.key.op!=Op::Gemv || n.key.sum!=Sum::WarpF32 ||
               n.key.weights!=Scalar::F16 || n.input.size()!=2)continue;
            const auto &w=sequence.buffers.at(n.input.at(0)),&x=sequence.buffers.at(n.input.at(1));
            require(w.device==n.device && x.device==n.device && w.address && x.address &&
                    w.bytes>=sizeof(half)*size_t(n.key.ld)*n.key.rows &&
                    x.bytes>=sizeof(float)*size_t(n.key.columns),"unbound decoder matrix");
            check(cudaSetDevice(n.device));
            const auto next=choose(n.key,n.device,static_cast<const half*>(w.address),
                                   static_cast<const float*>(x.address));
            changed|=n.chosen.impl!=next.impl || n.chosen.threads!=next.threads;
            n.chosen=next;
        }
        main.select();
        if(changed && front.exec){
            team.bind(sequence,main,true,[this](const Node &op,cudaStream_t s){emit(op,s);});
            check(cudaGraphExecDestroy(front.exec));front.exec=nullptr;
            sequence.segments.at(front.id).captured=false;
            front.bind(sequence,front.id,main,true,[this](const Node &op,cudaStream_t s){emit(op,s);},joined?2:1);
        }
        return changed;
    }
    void report_rows(std::ostream &out)const{
        scratch.dump(out,"mixer_workspace");
        team.report(out);
        if(team.graph_wait && team.active()){
            size_t got=0;
            for(const auto &side:team.sides)got+=side->graph.wait_in_graph;
            out<<"panel_waits captured="<<got<<" total="<<team.sides.size()
               <<" owner="<<(after_rows.exec?team.sides.size():0)<<"\n";
        }
        if(after_rows.exec)out<<"row_owner captured=1 first_position=1\n";
    }
    // The shard return and the route occupy the same owner stream. Publish
    // the original packet event before local work. Neither a helper wait
    // nor a mapped-page transfer is moved past its producer.
    void attach_after_rows(){
        const auto &local=ex.local_compute;
        if(ex.expert_order.last || !team.active() || !std::getenv("P60_CHAIN_OWNER") ||
                !joined || !front.exec || !local.exec || local.id!=1)return;
        require(pos==1 && front.d==d && local.d==d && !after_rows.exec,"invalid owner binding");
        after_rows.record(main,[&](cudaStream_t stream){
            team.capture_arrivals(stream);
            for(int i=sequence.segments.at(front.id).first;i<front.limit;++i)
                emit(sequence.ops.at(i),stream);
            if(!ex.remote.empty())check(cudaEventRecordWithFlags(main.done,stream,cudaEventRecordExternal));
            for(int i=ex.p.segments.at(local.id).first;i<local.limit;++i)
                ex.emit(ex.p.ops.at(i),stream);
        });
    }
    const Graph &entry()const{return team.active()?team.lead:front;}
    BlockInput input()const{
        return {q.get<float>(),k.get<float>(),v.get<float>(),residual_input,
                recurrent?log_decay.get<float>():nullptr,recurrent?beta.get<float>():nullptr};
    }
    cudaStream_t stream()const{return main.stream;}
    const float *output()const{return result.get<float>();}
    float *local_result(int device,int hidden){
        require(d==device && hidden==h,"residual is not on the same decoder device");
        return result.get<float>();
    }
    int *device_cursor(){return position.get<int>();}
    int tokens()const{return pos;}
    void step(){issue_block(false,nullptr);}
private:
    // Called after the first real position and any projection rebind.
    // Replay the chosen nodes, not a nested cudaGraphLaunch. Each node
    // keeps its original program identity and dynamically addressed state.
    void connect(DecoderBlock &next,Graph &edge)const{
        require(joined && next.joined && pos==1 && next.pos==pos && d==next.d &&
                main.stream==next.main.stream && result.p==next.residual_input &&
                h==next.h && m.length==next.m.length,"nonadjacent text graph binding");
        const auto &start=next.entry();
        if(!back.exec || !start.exec)return;
        // Captured after first-position tuning. Publish the original
        // packet at the route boundary, before doing any local expert work.
        const auto &local=next.ex.local_compute;
        const bool extend=!next.ex.expert_order.last && !next.team.active() && std::getenv("P60_CHAIN_OWNER") && local.exec && local.id==1;
        edge.record(main,[&](cudaStream_t s){
            for(int i=sequence.segments.at(back.id).first;i<back.limit;++i)emit(sequence.ops[i],s);
            for(int i=next.sequence.segments.at(start.id).first;i<start.limit;++i)
                next.emit(next.sequence.ops[i],s);
            if(extend){
                if(!next.ex.remote.empty())
                    check(cudaEventRecordWithFlags(next.main.done,s,cudaEventRecordExternal));
                for(int i=next.ex.p.segments.at(local.id).first;i<local.limit;++i)
                    next.ex.emit(next.ex.p.ops.at(i),s);
            }
        });
        next.linked_owner=extend && edge.exec;
    }
    void issue_block(bool front_done,const Graph *boundary,StageTrace *trace=nullptr,int next_rows=0,Submit q={},bool feed=true){
        require(pos<m.length,"context exhausted");
        auto issue=[this](const Node &n,cudaStream_t s){emit(n,s);};
        q.select(main);
        auto front_gap=trace?trace->open(main,front_done?"after_panel":"first_panel",team.rows):StageTrace::Mark{};
        if(!feed){
            require(!boundary && (!front_done || team.active()),"unexpected prefix link");
            if(team.active())team.run(sequence,main,front_done,issue,trace,false,q);
            q.launch(main,state_only);
            front_gap.close();q.advance(pos,m.length);
            return;
        }
        if(team.active())team.run(sequence,main,front_done,issue,trace,after_rows.exec!=nullptr,q);
        front_gap.close();
        auto mixer=trace?trace->open(main,"mixer_to_bank",team.rows):StageTrace::Mark{};
        if(after_rows.exec)q.launch(main,after_rows);
        else if(!front_done || team.active())q.issue(front,sequence,main,issue);
        if(joined)ex.dispatch(after_rows.exec || (front_done && linked_owner),q);else ex.step(q);
        mixer.close();
        auto link=trace?trace->open(main,boundary?"residual_next_panel":"final_residual",next_rows):StageTrace::Mark{};
        if(boundary)q.launch(main,*boundary);
        else q.issue(back,sequence,main,issue);
        link.close();
        q.advance(pos,m.length);
    }
public:
    void synchronize(){ex.synchronize();}
    ~DecoderBlock(){cudaSetDevice(d);cudaStreamSynchronize(main.stream);}
};
} // namespace p60
