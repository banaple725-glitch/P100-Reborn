#pragma once
#include "p60_calibrate.cuh"
#include "p60_file.cuh"
#include <iomanip>
#include <type_traits>
#include "p60_router_columns.cuh"
#include <iostream>
namespace p60 {
// Stable, structural deployment identity. No pointer, serving input, selected
// rank or free-memory snapshot is persisted in a tuning key.
inline std::string domain(const LayerSpec &l,const LayoutPlan &plan,const std::vector<Device>& devices,int owner){
    std::ostringstream s;
    const auto &r=l.route;
    s<<"cuda"<<CUDART_VERSION<<".o"<<owner<<".r"<<plan.ranked<<".view"<<plan.direct
     <<".h"<<l.hidden<<".i"<<l.intermediate<<".s"<<l.shared_width<<'.'<<l.shared_sigmoid
     <<'.'<<int(l.activation)<<'.'<<int(l.router)<<'.'<<int(l.shared_gate)<<'.'<<l.packed_routed<<l.native_branches
     <<".moe"<<r.experts<<'x'<<r.k<<'.'<<int(r.score)<<'.'<<int(r.post)<<'.'<<int(r.tie)
     <<'.'<<r.groups<<'.'<<r.keep<<'.'<<int(r.group)<<'.'<<r.selection_bias
     <<std::hexfloat<<'.'<<r.scale<<'.'<<r.clamp<<'.'<<r.denominator_bias;
    for(auto &d:devices){
        cudaDeviceProp p;check(cudaGetDeviceProperties(&p,d.id));
        s<<".d"<<d.id<<'-'<<d.cc<<'-'<<d.root<<'-'<<d.numa<<'-'<<p.multiProcessorCount<<'-'
         <<p.memoryBusWidth<<'-'<<p.pciDomainID<<'-'<<p.pciBusID<<'-'<<p.pciDeviceID;
    }
    for(auto &b:plan.placement.banks)s<<".b"<<b.device<<'-'<<b.begin<<'-'<<b.count;
    return s.str();
}
template<class W>
inline void measure_projection(Registry &db,const Key &k,int device,const W *weights,const std::vector<float>& input,const RouterBinary *binary=nullptr,bool resident=false){
    const bool native=k.op==Op::Logits && lookup(k).impl==Kernel::Logit256 && k.align>=16 && std::is_same_v<W,float>;
    require((native || k.sum==Sum::WarpF32) && input.size()==size_t(k.columns) && weights,"unsupported projection calibration");
    Lane lane(device);
    Storage matrix,x,y;
    if(!resident){
        matrix.reserve(device,sizeof(W)*size_t(k.ld)*k.rows);
        matrix.put(weights,matrix.bytes);
    }
    const W *bound=resident?weights:matrix.get<W>();
    x.reserve(device,4*input.size());y.reserve(device,4ull*k.rows);
    x.put(input.data(),x.bytes);
    auto issue=[&](Choice c){
        if constexpr(std::is_same_v<W,float>){
            if(native){
                if(c.impl==Kernel::Logit256)fast::original_logits<2048><<<k.rows,256,0,lane.stream>>>(
                    reinterpret_cast<const float2*>(bound),x.get<float2>(),y.get<float>());
                else fast::launch_columns(c,bound,x.get<float>(),y.get<float>(),lane.stream);
                check(cudaPeekAtLastError());
                return;
            }
        }
        if(c.impl==Kernel::AotRow || c.impl==Kernel::AotPair){
            binary->issue(k,c,bound,x.get<float>(),y.get<float>(),lane.stream);
        }else gemv(k,c,bound,x.get<float>(),y.get<float>(),lane.stream);
    };
    std::vector<float> ref(k.rows),result(k.rows);
    auto read=[&](float *v){
        check(cudaStreamSynchronize(lane.stream));
        check(cudaMemcpy(v,y.p,y.bytes,cudaMemcpyDeviceToHost));
    };
    issue(native?Choice{Kernel::Logit256,256,0}:Choice{Kernel::Warp,128,0});read(ref.data());
    for(float a:ref)require(std::isfinite(a),"nonfinite reference");
    KernelTrials trial(db,k,lane);
    auto candidates=native?Registry::variants(k,{Kernel::Logit256,Kernel::RouteColumns,Kernel::RouteStream}):
                      Registry::variants(k,{Kernel::Warp,Kernel::WarpPair,Kernel::WarpStreamPtx,Kernel::AotRow,Kernel::AotPair,Kernel::Rows2,Kernel::Rows4});
    for(auto c:candidates){
            const auto impl=c.impl;const int threads=c.threads;
            if((impl==Kernel::AotRow || impl==Kernel::AotPair) && (!binary || !k.binary_router()))continue;
            if(native && ((impl==Kernel::Logit256)!=(threads==256)))continue;
            issue(c);read(result.data());
            require(std::memcmp(ref.data(),result.data(),y.bytes)==0,"projection differs");
            double us=trial.measure(c,128,issue);
            std::cout<<(k.op==Op::Head?"head_candidate device="+std::to_string(device):
                k.op==Op::Gemv?"projection_candidate width="+std::to_string(k.columns)+" rows="+std::to_string(k.rows):
                std::string("router_candidate"))<<" impl="<<int(impl)<<" threads="<<threads<<" us="<<us<<" exact=1\n";
    }
}
// This is opt-in initialization for the GGUF component runner. NativeStep and
// PackedRouted preserve their own arithmetic. The frozen full model is separate.
inline Registry router_registry(const std::string &file,FileBank &model,const std::vector<Device>& cards,
                                int owner,ReturnPolicy policy,unsigned example,bool tune,const std::vector<float>* supplied=nullptr,
                                const RouterBinary *binary=nullptr,const std::string &binary_id={}){
    const auto &l=model.spec();
    auto plan=committed_layer(l,cards,owner,policy);
    auto scope=domain(l,plan,cards,owner);
    if(binary){
        require(!binary_id.empty(),"missing cubin build identity");
        int version=0;check(cudaDriverGetVersion(&version));
        scope+=".drv"+std::to_string(version)+".image"+binary_id;
    }
    Registry db(scope);
    db.load(file);
    auto k=l.key(Op::Logits,l.hidden,l.route.experts,int(plan.placement.banks.size()));
    k.cc=capability(owner);
    if(!tune || (k.sum!=Sum::WarpF32 && lookup(k).impl!=Kernel::Logit256))return db;
    bool found=db.measured(k);
    if(!found){
        auto src=model.view();
        auto x=supplied?*supplied:model.embedding(example);
        if(k.weights==Scalar::F32)measure_projection(db,k,owner,src.router_f32,x,binary);
        else measure_projection(db,k,owner,src.router,x);
        db.save(file);
    }
    Registry selected(scope);selected.load(file);
    require(selected.measured(k),"no persisted router implementation");
    auto choice=selected.bind(k);
    std::cout<<"router_binding source="<<(found?"cached":"new")<<" cc="<<k.cc
             <<" impl="<<int(choice.impl)<<" threads="<<choice.threads<<" banks="<<k.shards<<"\n";
    return selected;
}
} // namespace p60
