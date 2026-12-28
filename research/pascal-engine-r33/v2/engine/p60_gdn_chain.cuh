#pragma once
#include "p60_schedule.cuh"
#include "p60_hc_window.cuh"
#include "p60_gdn_native.cuh"
namespace p60 { namespace hc {
// Native Qwen4 single-card GDN. Input and output are the live storage of
// the adjoining HC operation, with no graph-time H2D weight transfers.
struct Recurrent {
    using Memory=fast::FieldMemory<16>;
    using Model=fast::FieldWeights<16>;
    static constexpr size_t StateBytes=offsetof(Memory,y);
    static_assert(StateBytes==98304+2097152);
    const Lane &lane;
    Window &window;
    Storage workspace,model,output_matrix,packet;
    Memory *mem=nullptr;
    Model *w=nullptr;
    float eps,factor;
    Program p;
    Graph compute;
    void emit(const Node &op,cudaStream_t s){
        switch(op.chosen.impl){
        case Kernel::BandInput:
            fast::gp100_dense_gemv<256,1><<<3088,256,0,s>>>(reinterpret_cast<const uint4*>(w->matrix),
                reinterpret_cast<const uint4*>(window.packed_activation()),mem->y,256,12352,256,12352);
            break;
        case Kernel::BandHistory:
            fast::field_history<16><<<65,32,0,s>>>(mem,w,eps/128.f,factor);
            break;
        case Kernel::BandState:
            fast::field_recur<16><<<256,64,0,s>>>(mem,factor);
            break;
        case Kernel::BandGate:
            fast::field_output<16><<<32,32,0,s>>>(mem,w,packet.get<half2>(),0,eps);
            break;
        case Kernel::BandOutput:
            fast::r15_dense<4096,1,2,32,2,false><<<1024,64,0,s>>>(output_matrix.get<uint4>(),packet.get<uint4>(),
                window.branch_result(),2048);
            break;
        default:throw std::runtime_error("GDN kernel contract");
        }
        check(cudaGetLastError());
    }
    Recurrent(const Lane &l,Window &front,const Model &mat,const half *output,float epsilon,
              const Registry &db,const void *initial=nullptr)
        :lane(l),window(front),eps(epsilon),factor(float(1.0/std::sqrt(128.0))){
        int d=lane.device;
        lane.select();
        require(window.branch_result() && output && epsilon>0 && std::isfinite(epsilon),"unbound recurrent HC");
        const int cc=query({d,0,0}).cc;
        model.reserve(d,sizeof(Model));w=model.get<Model>();
        check(cudaMemcpyAsync(w,&mat,sizeof(Model),cudaMemcpyHostToDevice,lane.stream));
        output_matrix.reserve(d,2048*4096*2);
        check(cudaMemcpyAsync(output_matrix.p,output,output_matrix.bytes,cudaMemcpyHostToDevice,lane.stream));
        workspace.reserve(d,sizeof(Memory));mem=workspace.get<Memory>();
        if(initial)check(cudaMemcpyAsync(mem,initial,StateBytes,cudaMemcpyHostToDevice,lane.stream));
        else check(cudaMemsetAsync(mem,0,StateBytes,lane.stream));
        check(cudaStreamSynchronize(lane.stream));
        packet.reserve(d,8192);
        const int seg=p.segment(d);
        const int act=p.buffer(d,4096,const_cast<half*>(window.packed_activation()),Dynamic::Token,"attn.hc.in",true);
        const int in_weights=p.buffer(d,sizeof(w->matrix),w->matrix,Dynamic::None,"gdn.projection",true);
        const int norms=p.buffer(d,offsetof(Model,matrix),w,Dynamic::None,"gdn.taps_and_scales",true);
        const int features=p.buffer(d,sizeof(mem->y),mem->y,Dynamic::Token,"gdn.qkv_z_gates");
        const int history=p.buffer(d,sizeof(mem->history),mem->history,Dynamic::History,"gdn.history",true);
        const int state=p.buffer(d,sizeof(mem->state),mem->state,Dynamic::History,"gdn.state",true);
        const int local=p.buffer(d,offsetof(Memory,attention)-offsetof(Memory,active),mem->active,Dynamic::Token,"gdn.normalized");
        const int value=p.buffer(d,sizeof(mem->attention),mem->attention,Dynamic::Token,"gdn.attention");
        const int gated=p.buffer(d,packet.bytes,packet.p,Dynamic::Token,"gdn.gated");
        const int out_matrix=p.buffer(d,output_matrix.bytes,output_matrix.p,Dynamic::None,"gdn.output",true);
        const int projected=p.buffer(d,8192,window.branch_result(),Dynamic::Token,"hc.attn.projection",true);
        auto add=[&](Op op,int rows,int columns,std::vector<int> in,std::vector<int> out){
            Key k;k.op=op;k.cc=cc;k.align=16;k.columns=k.ld=columns;k.rows=rows;k.semantics=16;k.layout=Layout::GdnBands;
            k.sum=op==Op::Gemv?Sum::LegacyDenseF16:Sum::OrderedF32;
            k.input=k.weights=op==Op::Gemv?Scalar::F16:Scalar::F32;
            k.output=op==Op::DeltaNormGate?Scalar::F16:Scalar::F32;
            p.add(seg,k,db.bind(k),in,out);
        };
        add(Op::Gemv,12352,2048,{act,in_weights},{features});
        add(Op::History,8192,4,{features,norms,history},{history,local});
        add(Op::Recur,4096,128,{state,local},{state,value});
        add(Op::DeltaNormGate,32,128,{value,features,norms},{gated});
        add(Op::Gemv,2048,4096,{gated,out_matrix},{projected});
        compute.bind(p,seg,lane,true,[this](const Node &n,cudaStream_t s){emit(n,s);});
    }
    ~Recurrent(){cudaSetDevice(lane.device);cudaStreamSynchronize(lane.stream);}
    void step(Submit q={}){
        q.select(lane);
        q.issue(compute,p,lane,[this](const Node &n,cudaStream_t s){emit(n,s);});
    }
    void import_state(const void *src,size_t bytes){
        require(src && bytes==StateBytes,"GDN restore shape");
        lane.select();
        check(cudaMemcpyAsync(mem,src,bytes,cudaMemcpyHostToDevice,lane.stream));
        check(cudaStreamSynchronize(lane.stream));
    }
    void export_state(void *target,size_t bytes)const{
        require(target && bytes==StateBytes,"GDN snapshot shape");
        lane.select();
        check(cudaMemcpyAsync(target,mem,StateBytes,cudaMemcpyDeviceToHost,lane.stream));
        check(cudaStreamSynchronize(lane.stream));
    }
};
}}
