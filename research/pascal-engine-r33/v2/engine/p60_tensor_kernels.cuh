#pragma once
#include "p60_calibrate.cuh"
#include "p60_host_input.cuh"
#include "p60_linear.cuh"
#include "p60_tensor_plan.cuh"
#include "p60_sink_gqa.cuh"
namespace p60 { namespace tensor {
using kernels::sum32;
using math::accumulate4;
using math::product;
using math::Projection;
inline bool enabled(const char *name){
    const char *v=std::getenv(name);return v && std::strcmp(v,"1")==0;
}
static __global__ void add_shards(float *x,const float *base,const float *others,const float *bias,int h,int cards){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=h)return;
    float z=base[i];
    for(int j=1;j<cards;++j)z+=__ldcv(others+(j-1)*h+i);
    if(bias)z+=bias[i];
    x[i]+=z;
}
static __global__ void rms(const float *x,const float *gamma,float *y,int h,float eps,int *pos,const int *cursor){
    __shared__ float parts[8];
    const int t=threadIdx.x;
    float ss=0;
    for(int j=t;j<h;j+=256)ss=__fmaf_rn(x[j],x[j],ss);
    float a=rsqrtf(kernels::block_value<false>(ss,parts)/h+eps);
    for(int j=t;j<h;j+=256)y[j]=(x[j]*a)*gamma[j];
    if(!t && pos)*pos=*cursor;
}
static __global__ void advance(int *cursor){++*cursor;}

inline Key shape_key(Op op,int dev,int cc,int cols,int rows,int e,int k,int n){
    Key a;a.op=op;a.binding_device=dev;a.cc=cc;a.align=16;a.columns=a.ld=cols;
    a.rows=rows;a.experts=e;a.k=k;a.shards=n;
    return a;
}
inline Key matrix_key(Op op,int dev,int cc,int cols,int rows,int e,int k,int n){
    auto a=shape_key(op,dev,cc,cols,rows,e,k,n);
    a.layout=Layout::BiasedRow;a.sum=Sum::VectorF32;
    return a;
}
struct Selection {
    Registry db;
    int measured=0,reused=0,restored=0;
    std::set<std::string> learned;
    double calibration_ms=0;
    bool tune;
    bool requested(const Key &k)const{
        if(!tune)return false;
        if(!enabled("P60_TENSOR_SELECT_LIMITED"))return true;
        if(k.op==Op::GateUp || k.op==Op::Down)return enabled("P60_TENSOR_TUNE_EXPERTS");
        return k.op==Op::Head && enabled("P60_TENSOR_TUNE_HEAD");
    }
    std::string file;
    explicit Selection(std::string scope,std::string path,bool enabled):
        db(std::move(scope)),tune(enabled),file(std::move(path)){db.load(file);}
    template<class Tape,class F> Choice pick(const Key &k,Tape &tape,F issue){
        auto def=db.bind(k);
        require(def.impl==Kernel::Vector4 || def.impl==Kernel::Vector8,"unbound vector projection");
        if(db.measured(k)){
            ++reused;
            if(!learned.count(k.identity()))++restored;
            return def;
        }
        if(!requested(k))return def;
        tape.materialize_inputs();
        auto &lane=tape.parts.back()->lane;
        learned.insert(k.identity());
        // Use the first real invocation at this shape. One producer stream,
        // one device clock. The normal operation is reissued afterwards.
        auto begin=std::chrono::steady_clock::now();
        KernelTrials timer(db,k,lane);
        auto run=[&](Choice c){issue(c,lane.stream);};
        for(auto c:Registry::variants(k,{Kernel::Vector4,Kernel::Vector8},{128,256,64})){
            run(c);
            timer.measure(c,3,run);++measured;
        }
        calibration_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
        return db.bind(k);
    }
};
}} // p60::tensor

