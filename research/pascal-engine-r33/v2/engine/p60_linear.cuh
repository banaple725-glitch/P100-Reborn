#pragma once
#include "p60_runtime.cuh"
#include "p60_r14.cuh"
#include "p60_project_pairs.cuh"
#include "p60_double_stripe.cuh"
#include "p60_vector_math.cuh"

namespace p60 { namespace dense {
// One row-major projection with explicit storage, accumulation and optional
// post-reduction bias. The model supplies tensor ids, not launch geometry.
// Device addresses always come from the Program that owns those ids.
struct Bindings {
    int weights,input,output,bias=-1;
    std::vector<int> reads()const{
        std::vector<int> ids{weights,input};
        if(bias>=0)ids.push_back(bias);
        return ids;
    }
};
struct Linear {
    Key key;
    Bindings io;
    const half *matrix;
    const void *x;
    const float *bias;
    float *y;

    static Linear bind(const Program &p,Key k,Bindings v){
        const auto &a=p.buffers.at(v.weights),&b=p.buffers.at(v.input),&c=p.buffers.at(v.output);
        require((k.op==Op::Gemv || k.op==Op::Logits || k.op==Op::Head) && k.valid() &&
                k.weights==Scalar::F16 && k.output==Scalar::F32 && k.columns==k.ld &&
                (k.input==Scalar::F16 || k.input==Scalar::F32) && c.device>=0 &&
                a.device==c.device && b.device==c.device && (k.binding_device<0 || k.binding_device==c.device) &&
                a.bytes>=size_t(k.rows)*k.columns*2 && b.bytes>=size_t(k.columns)*(k.input==Scalar::F16?2:4) &&
                c.bytes>=size_t(k.rows)*4 && a.address && b.address && c.address && b.address!=c.address,
                "invalid dense projection tensors");
        const float *bias=nullptr;
        if(v.bias>=0){
            auto &d=p.buffers.at(v.bias);
            require(k.sum==Sum::VectorF32 && d.device==c.device && d.address && d.bytes>=size_t(k.rows)*4,
                    "invalid projection bias");
            bias=static_cast<const float*>(d.address);
        }
        if(k.sum==Sum::VectorF32){
            k.layout=Layout::BiasedRow;k.semantics=bias?1:0;
        }else if(k.sum==Sum::LegacyDenseF16){
            k.layout=Layout::DensePanel;k.semantics=0;k.binding_device=c.device;
        }else require(k.sum==Sum::WarpF32 || k.sum==Sum::SerialF32,"unbound projection order");
        return {k,v,static_cast<const half*>(a.address),b.address,bias,static_cast<float*>(c.address)};
    }
    Choice select(const Registry &db)const{
        auto c=db.bind(key);
        if(c.impl==Kernel::DenseFour || c.impl==Kernel::DenseWarp || c.impl==Kernel::DenseDuo || c.impl==Kernel::DenseStripe){
            if(auto rows=std::getenv("P60_PROJECT_ROWS")){
                auto candidate=Registry::variants(key,{rows[0]=='2'?Kernel::DenseDuo:Kernel::DenseWarp},{128});
                require(!candidate.empty(),"projection row count is not available");
                c=candidate.front();
            }
        }
        return c;
    }
    int add(Program &p,int seg,const Registry &db)const{
        return p.add(seg,key,select(db),io.reads(),{io.output});
    }
    void issue(Choice c,cudaStream_t st)const{
        const int r=key.rows;
        if(key.sum==Sum::LegacyDenseF16){
            auto w=reinterpret_cast<const uint4*>(matrix);
            auto in=static_cast<const uint4*>(x);
            if(c.impl==Kernel::DenseStripe)fast::double_stripe_2048<<<r/4,128,0,st>>>(w,in,y);
            else if(c.impl==Kernel::DenseDuo)fast::project_2048<2><<<r/8,128,0,st>>>(w,in,y);
            else if(c.impl==Kernel::DenseWarp)fast::project_2048<1><<<r/4,128,0,st>>>(w,in,y);
            else fast::gp100_dense_gemv<256,1><<<r/4,256,0,st>>>(w,in,y,256,r,256,r);
        }else if(key.sum==Sum::VectorF32){
            math::multiply({matrix,static_cast<const float*>(x),bias,y,key.columns,r},c,st);
        }else gemv(key,c,matrix,static_cast<const float*>(x),y,st);
    }
    static void issue(const Program &p,const Node &n,cudaStream_t st){
        const Bindings v{n.input[0],n.input[1],n.output[0],n.input.size()==3?n.input[2]:-1};
        bind(p,n.key,v).issue(n.chosen,st);
    }
};
// Compile the small FP16 panels by contract, independently of the layer
// (e.g. a recurrent front, auxiliary embedding or sparse attention).
inline int panel(Program &p,int seg,const Registry &db,int cc,int rows,Bindings v){
    Key k;k.cc=cc;k.align=16;k.ld=k.columns=2048;k.rows=rows;
    k.input=Scalar::F16;k.sum=Sum::LegacyDenseF16;
    return Linear::bind(p,k,v).add(p,seg,db);
}
}} // namespace p60::dense

