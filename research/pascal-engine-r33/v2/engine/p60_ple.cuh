#pragma once
#include "p60_table_task.hpp"
#include "p60_row_fetch.hpp"
#include "p60_linear.cuh"
#include "p60_mapped_file.hpp"
#include <cstring>
#include "p60_fir.cuh"
#include "p60_schedule.cuh"
#include "p60_boundaries.cuh"
#include "p60_q4_block.cuh"
namespace p60 { namespace hc {
struct PleConfig {
    uint64_t table,rows;
    size_t matrix[6],head[3];
    int layer,eos;
    int position=0,recent[2]{};
    std::vector<char> history;
    uint64_t hash[3],offset[16],range[16];
    void read(const std::string &path){
        std::ifstream in(path);
        require(bool(in>>layer>>eos>>table>>rows) && layer>=0 && rows && eos>=0,"PLE metadata");
        for(auto &x:hash)in>>x;
        for(auto &x:offset)in>>x;
        for(auto &x:range)in>>x;
        for(auto &x:matrix)in>>x;
        for(auto &x:head)in>>x;
        require(bool(in),"truncated PLE description");
        for(int j=0;j<16;++j)require(range[j] && offset[j]<rows && range[j]<=rows-offset[j],"PLE vocabulary bounds");
    }
};
static __global__ void repeat_token(const float4 *token,float4 *out){
    const int i=blockIdx.x*128+threadIdx.x;
    out[512+i]=token[i%512];
}
static __device__ __forceinline__ float plane_sum(float u,float *buffer){
    const int t=threadIdx.x,lane=t&31;
    u=fast::sum_xor<32>(u);
    if(!lane)buffer[t/32]=u;
    __syncthreads();
    return fast::sum_xor<32>(lane<16?buffer[lane]:0.f);
}
static __device__ __forceinline__ float norm_squared(float4 v){
    float s=0.f;s+=v.x*v.x+v.y*v.y+v.z*v.z+v.w*v.w;return s;
}
template<bool Ordered,int Lanes=512> static __global__ void ple_score(const float4 *key,const float4 *value,const float4 *hidden,
        const float4 *wk,const float4 *wq,const float4 *wc,float4 *gated,float4 *conv,float eps){
    int t=threadIdx.x,i=blockIdx.x*512+t,channel=i%2048;
    __shared__ float scratch[4][16];
    const auto k=key[i],q=hidden[i],a=wk[channel],b=wq[channel];
    const float sk=rsqrtf(plane_sum(norm_squared(k),scratch[0])/2048+eps);
    const float sq=rsqrtf(plane_sum(norm_squared(q),scratch[1])/2048+eps);
    float dot=0;
    if constexpr(Ordered){
        // Ordered SUM_ROWS uses fewer active lanes for many independent
        // rows. Preserve the eight running sums and their merge order.
        static_assert(Lanes==128 || Lanes==512);
        __shared__ float4 materialized[512];
        #define DOT4(c) __fmul_rn((sk*k.c)*a.c,(sq*q.c)*b.c)
        materialized[t]=make_float4(DOT4(x),DOT4(y),DOT4(z),DOT4(w));
        #undef DOT4
        __syncthreads();
        const auto *x=reinterpret_cast<const float*>(materialized);
        if(t<Lanes){
            #pragma unroll
            for(int j=0;j<8;++j){
                float sum=0.f;
                #pragma unroll
                for(int pos=j*Lanes;pos<2048;pos+=8*Lanes)sum=__fadd_rn(sum,x[t+pos]);
                dot=__fadd_rn(dot,sum);
            }
        }
    }else{
    #define P60_SCORE(c) dot+=((sk*k.c)*a.c)*((sq*q.c)*b.c)
    P60_SCORE(x);P60_SCORE(y);P60_SCORE(z);P60_SCORE(w);
    #undef P60_SCORE
    }
    float s=plane_sum(dot,scratch[2])*0.02209708691207961f;
    float sign=s>0.f?1.f:s<0.f?-1.f:0.f;
    float weight=1.f/(1.f+expf(-sign*sqrtf(fmaxf(fabsf(s),1.e-6f))));
    float4 v=value[blockIdx.x/4*512+t];
    float4 y=make_float4(v.x*weight,v.y*weight,v.z*weight,v.w*weight);
    gated[i]=y;
    float sc=rsqrtf(plane_sum(norm_squared(y),scratch[3])/2048+eps);
    const auto w=wc[channel];
    conv[i]=make_float4((sc*y.x)*w.x,(sc*y.y)*w.y,(sc*y.z)*w.z,(sc*y.w)*w.w);
}
static __global__ void ple_update(float *x,const float *gated,const float *conv){
    const unsigned i=blockIdx.x*128+threadIdx.x;
    const float z=conv[i];
    x[i]+=gated[i]+z/(1.f+expf(-z));
}
class TokenPath {
    friend class HybridCheckpoint;
    const PleConfig config;
    const Lane &lane;
    float *initial,*hidden;
    std::ifstream &file;
    std::unique_ptr<MappedFile> rows;
    const unsigned char *table=nullptr;
    std::unique_ptr<backend::RowFetch<4>> readers;
    using InputClock=std::chrono::steady_clock;
    int read_count=0,slow_reads=0;
    double read_ms=0,slow_ms=0,peak_ms=0;
    const bool price_reads=std::getenv("P60_READ_TIMES")!=nullptr;
    float eps;
    int recent[2];
    Program p;
    Storage host,index,projection,kn,qn,cn,weights,taps,window,response,normalized,branch;
    std::unique_ptr<Lane> helper;
    Storage reply,mailbox,observed_before,observed_silu;
    const bool fir=std::getenv("P60_FIR_RESIDUAL")!=nullptr;
    Graph front,remote,update;
    const bool ordered=std::getenv("P60_PLE_ORDERED")!=nullptr;
    void issue(const Node &n,cudaStream_t s)const{
        switch(n.chosen.impl){
        case Kernel::BroadcastHc:
            repeat_token<<<12,128,0,s>>>(reinterpret_cast<float4*>(initial),reinterpret_cast<float4*>(initial));break;
        case Kernel::HostBridge:{
            const auto &src=p.buffers.at(n.input[0]),&dst=p.buffers.at(n.output[0]);
            require(src.bytes==dst.bytes && ((src.device<0)!=(dst.device<0)),"PLE bridge");
            const auto dir=src.device<0?cudaMemcpyHostToDevice:cudaMemcpyDeviceToHost;
            check(cudaMemcpyAsync(dst.address,src.address,src.bytes,dir,s));break;
        }
        case Kernel::DenseFour:case Kernel::DenseWarp:case Kernel::DenseDuo:case Kernel::DenseStripe:
            dense::Linear::issue(p,n,s);break;
        case Kernel::PleScoreOrdered:
        case Kernel::PleScore:{
            auto launch=n.chosen.impl==Kernel::PleScoreOrdered?ple_score<true>:ple_score<false>;
            launch<<<4,512,0,s>>>(projection.get<float4>(),projection.get<float4>(32768),
                 reinterpret_cast<float4*>(hidden),kn.get<float4>(),qn.get<float4>(),cn.get<float4>(),
                 response.get<float4>(),normalized.get<float4>(),eps);break;
        }
        case Kernel::FirResidual:
        case Kernel::PleConv:{
            const bool fused=n.chosen.impl==Kernel::FirResidual;
            if(fused && observed_before.p)
                check(cudaMemcpyAsync(observed_before.p,hidden,32768,cudaMemcpyDeviceToDevice,s));
            fast::history_fir4<3,128><<<64,128,0,s>>>(window.get<float>(),normalized.get<float>(),taps.get<half2>(),
                window.get<float>(),static_cast<float*>(branch.p),response.get<float>(),hidden,
                fused?hidden:nullptr,static_cast<float*>(observed_silu.p));
            break;
        }
        case Kernel::PleAdd:
            if(observed_before.p)
                check(cudaMemcpyAsync(observed_before.p,hidden,32768,cudaMemcpyDeviceToDevice,s));
            ple_update<<<64,128,0,s>>>(hidden,response.get<float>(),branch.get<float>());break;
        default:throw std::runtime_error("unbound PLE operation");
        }
        check(cudaGetLastError());
    }
public:
    TokenPath(const char *model,const PleConfig &c,const Lane &l,std::ifstream &in,float *start,float *at,float epsilon,const Registry &db,int worker=-1)
        :config(c),lane(l),initial(start),hidden(at),file(in),eps(epsilon),recent{c.eos,c.eos}{
        const int d=lane.device;
        if(std::getenv("P60_INPUT_VIEWS")){
            require(c.rows && c.rows<=SIZE_MAX/256 && c.table<=SIZE_MAX,"PLE table extent");
            rows=std::make_unique<MappedFile>(model,c.table,256*c.rows);
            table=rows->view(0,256*c.rows);
            if(const char *n=std::getenv("P60_INPUT_READERS")){
                rows->random_access();
                if(std::atoi(n)==4){
                    require(c.rows<=INT32_MAX,"indexed table exceeds reader range");
                    readers=std::make_unique<backend::RowFetch<4>>();
                }
            }
        }
        if(std::getenv("P60_TRACE_BOUNDARIES")){
            observed_before.reserve(d,32768);
            if(fir)observed_silu.reserve(d,32768);
        }
        lane.select();
        const int cc=query({d,0,0}).cc;
        if(worker>=0){
            require(worker!=d && c.layer>0,"invalid PLE worker");
            helper=std::make_unique<Lane>(worker);
        }
        const Lane &producer=helper?*helper:lane;
        const int wc=helper?query({worker,0,0}).cc:cc;
        auto load=[&](Storage &b,int part,size_t bytes,size_t offset=0){
            auto data=tensor<char>(file,c.matrix[part],bytes);
            const auto &dst=part<2?producer:lane;
            dst.select();
            check(cudaMemcpyAsync(b.get<char>(offset),data.data(),bytes,cudaMemcpyHostToDevice,dst.stream));
            check(cudaStreamSynchronize(dst.stream));
        };
        auto buf=[&](Storage &b,size_t sz,Dynamic role,const char *name,int part=-1){
            b.reserve(d,sz);
            if(part>=0)load(b,part,sz);
            return p.buffer(d,sz,b.p,role,name,role!=Dynamic::Token);
        };
        host.reserve(-1,4096);
        const int source=p.buffer(-1,4096,host.p,Dynamic::Token,"ple.cpu",true);
        const int x=p.buffer(d,32768,initial,Dynamic::Token,"ple.embedding",true);
        const int next=p.buffer(d,32768,hidden,Dynamic::Token,"ple.residual",true);
        const int device=producer.device;
        index.reserve(device,4096);weights.reserve(device,10240*4096);
        const int word=p.buffer(device,index.bytes,index.p,Dynamic::Token,"ple.rows",false);
        const int w=p.buffer(device,weights.bytes,weights.p,Dynamic::None,"ple.kv",true);
        load(weights,0,8192*4096);load(weights,1,2048*4096,8192*4096);
        lane.select();
        const int k=buf(kn,32768,Dynamic::None,"ple.key_norm",2),q=buf(qn,32768,Dynamic::None,"ple.query_norm",3);
        const int v=buf(cn,32768,Dynamic::None,"ple.conv_norm",4),t=buf(taps,65536,Dynamic::None,"ple.taps",5);
        const int h=buf(window,9*32768,Dynamic::History,"ple.history");
        if(c.position){
            require(c.history.size()==window.bytes,"PLE history length");
            recent[0]=c.recent[0];recent[1]=recent[0]==c.eos?c.eos:c.recent[1];
            check(cudaMemcpyAsync(window.p,c.history.data(),window.bytes,cudaMemcpyHostToDevice,l.stream));
        }else check(cudaMemsetAsync(window.p,0,window.bytes,l.stream));
        check(cudaStreamSynchronize(l.stream));
        const int kv=buf(projection,40960,Dynamic::Token,"ple.project");
        const int val=buf(response,32768,Dynamic::Token,"ple.gated"),conv=buf(normalized,32768,Dynamic::Token,"ple.normal");
        const int out=fir && !observed_before.p?-1:buf(branch,32768,Dynamic::Token,"ple.out");
        auto append=[&](int seg,Op op,std::vector<int> in,std::vector<int> dest){
            Key r;r.cc=p.segments.at(seg).device==d?cc:wc;r.op=op;r.align=16;r.columns=r.ld=2048;r.rows=4;r.layout=Layout::PleFour;
            r.weights=Scalar::F32;r.semantics=4;r.sum=Sum::OrderedF32;
            if(ordered && op==Op::SigmoidGate)r.semantics=512;
            if(op==Op::Conv4){r.weights=Scalar::F16;if(fir)r.semantics=9;}
            if(op==Op::TransferIn || op==Op::TransferOut){
                r.layout=Layout::MappedPacket;r.rows=1;r.columns=r.ld=int(p.buffers.at(in[0]).bytes);
                r.input=r.weights=r.output=in[0]==source?Scalar::F16:Scalar::F32;r.semantics=0;
            }
            p.add(seg,r,db.bind(r),in,dest);
        };
        int id=p.segment(d);
        append(id,Op::LayoutCopy,{x},{x});
        auto emit=[this](const Node &n,cudaStream_t s){issue(n,s);};
        int bridge=-1,result=kv;
        if(helper){
            front.bind(p,id,lane,true,emit);
            id=p.segment(device);
            reply.reserve(device,40960);mailbox.reserve(-1,40960);
            result=p.buffer(device,40960,reply.p,Dynamic::Token,"ple.worker",false);
            bridge=p.buffer(-1,40960,mailbox.p,Dynamic::Token,"ple.mail",true);
        }
        append(id,Op::TransferIn,{source},{word});
        dense::panel(p,id,db,wc,10240,{w,word,result});
        if(helper){
            append(id,Op::TransferOut,{result},{bridge});
            remote.bind(p,id,producer,true,emit,1,true);
        }else front.bind(p,id,lane,true,emit);
        lane.select();
        id=p.segment(d);
        if(helper)append(id,Op::TransferIn,{bridge},{kv});
        append(id,Op::SigmoidGate,{next,kv,k,q,v},{val,conv});
        if(fir){
            std::vector<int> writes{h,next};
            if(out>=0)writes.push_back(out);
            append(id,Op::Conv4,{conv,t,h,val,next},std::move(writes));
        }else{
            append(id,Op::Conv4,{conv,t,h},{out,h});
            append(id,Op::Residual,{next,val,out},{next});
        }
        update.bind(p,id,lane,true,emit);
    }
    void prepare_input(backend::TableTask &task,bool panel)const{
        if(table && std::getenv("P60_SCAN_TABLE"))
            task.prepare(table,256*config.rows,panel && std::getenv("P60_ASYNC_INPUT_TABLE"),
                         std::getenv("P60_THREADS_LOCAL")!=nullptr);
    }
    void gather(int token,char *packet){
        // One row per head. Offsets and vocabulary lengths are read once
        // from the model; the large embedding table remains file-backed.
        uint64_t a=uint64_t(token)*config.hash[0];
        const unsigned char *sources[16];
        int32_t indices[16];
        for(int n=0;n<2;++n){
            a^=uint64_t(recent[n])*config.hash[n+1];
            for(int j=8*n;j<8*n+8;++j){
                const uint64_t id=config.offset[j]+a%config.range[j];
                if(table){
                    // Per-head bounds were checked once in PleConfig.
                    const auto *src=sources[j]=table+256*id;
                    if(readers)indices[j]=int32_t(id);
                    else for(int k=0;k<256;k+=64)__builtin_prefetch(src+k,0,0);
                }else{
                    file.seekg(config.table+256*id);
                    require(bool(file.read(packet+256*j,256)),"truncated PLE row");
                }
            }
        }
        if(readers)readers->request(table,indices,16,256);
        if(table)for(int j=0;j<16;++j)std::memcpy(packet+256*j,sources[j],256);
        recent[1]=token==config.eos?config.eos:recent[0];recent[0]=token;
    }
    void export_window(void *dst,size_t bytes)const{
        require(dst && bytes==window.bytes,"PLE history export");
        lane.select();
        check(cudaMemcpyAsync(dst,window.p,bytes,cudaMemcpyDeviceToHost,lane.stream));
        check(cudaStreamSynchronize(lane.stream));
    }
    void import_window(const void *src,size_t bytes){
        require(src && bytes==window.bytes,"PLE history import");
        lane.select();
        check(cudaMemcpyAsync(window.p,src,bytes,cudaMemcpyHostToDevice,lane.stream));
        check(cudaStreamSynchronize(lane.stream));
    }
    void dump_reads(std::ostream &out)const{
        if(price_reads)out<<"input_read readers="<<(readers?4:1)<<" steps="<<read_count
                          <<" total_ms="<<read_ms<<" over_1ms="<<slow_reads
                          <<" slow_ms="<<slow_ms<<" peak_ms="<<peak_ms<<"\n";
    }
    void begin(int token){
        auto start=price_reads?InputClock::now():InputClock::time_point{};
        gather(token,host.get<char>());
        if(price_reads){
            const double ms=std::chrono::duration<double,std::milli>(InputClock::now()-start).count();
            ++read_count;read_ms+=ms;peak_ms=std::max(peak_ms,ms);
            if(ms>=1.){++slow_reads;slow_ms+=ms;}
        }
        // The indexed rows depend only on already committed token IDs.
        // Launch before the owner enters layer zero, then join at PLE.
        if(helper){
            helper->select();
            remote.issue(p,*helper,[this](const Node &n,cudaStream_t s){issue(n,s);});
            if(!remote.event_in_graph)helper->publish();
        }
        lane.select();
        front.issue(p,lane,[this](const Node &n,cudaStream_t s){issue(n,s);});
    }
    void apply(Submit q={}){
        q.select(lane);
        if(helper)q.wait(lane,*helper);
        q.issue(update,p,lane,[this](const Node &n,cudaStream_t s){issue(n,s);});
    }
    void observe(BoundaryTrace &trace,size_t t)const{
        if(fir)trace.save(lane,config.layer,t,"post",{{"silu",observed_silu.p,32768},{"hidden",hidden,32768}});
        trace.save(lane,config.layer,t,"ple",{{"pre",observed_before.p,32768},{"gated",response.p,32768},
            {"normalized",normalized.p,32768},{"fir",branch.p,32768},{"history",window.p,window.bytes}});
    }
    const Program &program()const{return p;}
    void dump(std::ostream &s)const{
        if(table)s<<"input_views rows=16 row_bytes=256 packet_bytes=4096\n";
        s<<"fir_residual "<<int(fir)<<"\n";
        s<<"ple_order "<<(ordered?512:4)<<"\n";
        s<<"ple_worker "<<int(bool(helper))<<" "<<mailbox.bytes<<"\n";
        p.dump(s);
    }
};
}}