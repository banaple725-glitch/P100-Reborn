#pragma once
#include "p60_linear.cuh"
#include "p60_votes.cuh"

namespace p60 { namespace language {
// Head rows are contiguous on each device. Only a global-id candidate
// crosses devices. The reduction contract is identical for both policies.
template<bool Vector>
static __global__ void project_votes(const half *__restrict__ w,const float *__restrict__ x,
                                    int width,int rows,int first,Best *partials){
    __shared__ Best group[8];
    const int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    const int r=8*blockIdx.x+warp;
    Best local{-FLT_MAX,INT_MAX};
    if(r<rows){
        const half *v=w+size_t(r)*width;
        float z=Vector?math::product<true>(v,x,width):kernels::dot(v,x,width);
        if(!lane)local=Best{z,first+r};
    }
    if(!lane)group[warp]=local;
    __syncthreads();
    if(!warp){
        TokenVote op;
        local=lane<8?group[lane]:op.empty();
        #pragma unroll
        for(int d=4;d;d>>=1)local=op.merge(local,op.next(local,d));
        if(!lane)partials[blockIdx.x]=local;
    }
}
struct Readout {
    struct Buffers {int weight,input,logits,partials,winner;};
    static bool compact(){return std::getenv("P60_COMPACT_VOTE")!=nullptr;}
    static int tile(){return compact()?8:vote_width;}
    static int parts(int rows){return div_up(rows,tile());}
    static size_t scores(int rows){return compact()?0:sizeof(float)*size_t(rows);}
    static size_t workspace(int rows){return sizeof(Best)*parts(rows);}

    // The original projection is retained when a dense output is required.
    // Fusion is legal only for a greedy readout without other score users.
    template<class Select,class Emit>
    static void lower(Program &p,const Registry &db,Key k,Buffers b,bool device,Select select,Emit emit){
        require(k.op==Op::Head && k.input==Scalar::F32 && k.weights==Scalar::F16 &&
                k.columns==k.ld && k.output==Scalar::F32,"unsupported readout projection");
        const int rows=k.rows,blocks=parts(rows);
        auto key=[&](int cols,int extent,int step){
            Key a;
            a.op=Op::TopOne;a.cc=k.cc;a.shards=k.shards;a.align=4;
            a.binding_device=k.binding_device;a.ld=a.columns=cols;a.rows=extent;
            a.semantics=step;a.weights=Scalar::F32;a.output=Scalar::I32;
            if(step==3)a.input=Scalar::I32;
            return a;
        };
        if(device)require(b.partials>=0 && p.buffers.at(b.partials).bytes>=workspace(rows),
                          "vocabulary vote workspace");
        if(compact()){
            require(device && b.logits<0,"compact vocabulary requires a sole device argmax");
            k.layout=Layout::VoteTiles;k.semantics=0;k.output=Scalar::I32;
            auto &w=p.buffers.at(b.weight),&x=p.buffers.at(b.input);
            require(w.bytes>=2ull*rows*k.columns && x.bytes>=4ull*k.columns &&
                    w.device==k.binding_device && x.device==w.device,"vocabulary weights or input");
            emit(k,db.bind(k),{b.weight,b.input},b.partials);
        }else{
            auto mat=dense::Linear::bind(p,k,{b.weight,b.input,b.logits});
            emit(mat.key,select(mat),mat.io.reads(),b.logits);
            auto a=key(rows,device?blocks:1,device?2:1);
            emit(a,db.bind(a),{b.logits},device?b.partials:b.winner);
        }
        if(device){
            auto a=key(blocks,1,3);
            emit(a,db.bind(a),{b.partials},b.winner);
        }
    }
    static Key join(int cc,int owner,int count){
        Key k;
        k.cc=cc;k.op=Op::Join;k.binding_device=owner;
        k.ld=k.columns=k.shards=count;k.rows=1;k.align=4;
        k.semantics=2;k.layout=Layout::MappedPacket;k.input=k.output=Scalar::I32;
        k.weights=Scalar::F32;
        return k;
    }
    static void issue(const Program &p,Key k,Choice c,const std::vector<int> &in,int out,int first,cudaStream_t st){
        auto src=[&](int i){return p.buffers.at(in.at(i)).address;};
        auto *dst=p.buffers.at(out).address;
        if(k.op==Op::Join){
            finish_votes<<<1,256,0,st>>>(static_cast<Best *>(src(0)),k.columns,
                static_cast<int *>(src(k.columns)),static_cast<int *>(dst));
        }else if(k.op==Op::Head && c.impl==Kernel::RowVote){
            auto *w=static_cast<const half *>(src(0));auto *x=static_cast<const float *>(src(1));
            auto *tiles=static_cast<Best *>(dst);
            int n=div_up(k.rows,8);
            if(k.sum==Sum::VectorF32)project_votes<true><<<n,256,0,st>>>(w,x,k.columns,k.rows,first,tiles);
            else project_votes<false><<<n,256,0,st>>>(w,x,k.columns,k.rows,first,tiles);
        }else if(k.op==Op::Head){
            dense::Linear::bind(p,k,{in[0],in[1],out}).issue(c,st);
        }else if(k.semantics==2){
            local_votes<<<k.rows,256,0,st>>>(static_cast<float *>(src(0)),k.columns,first,static_cast<Best *>(dst));
        }else if(k.semantics==3){
            pick_shard<<<1,256,0,st>>>(static_cast<Best *>(src(0)),k.columns,static_cast<Best *>(dst));
        }else{
            choose<<<1,256,0,st>>>(static_cast<float *>(src(0)),k.columns,first,static_cast<Best *>(dst));
        }
    }
};
}}

