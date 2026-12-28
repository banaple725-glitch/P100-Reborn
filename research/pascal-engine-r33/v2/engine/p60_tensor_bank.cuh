#pragma once
#include "p60_tensor_kernels.cuh"
namespace p60 { namespace tensor {
struct WindowReplica {
    Storage qkv,bias,output,sink;
};
struct TensorLayer {
    WindowReplica local;
    ResidentKV kv;
    Storage pre,post,qkv,qkv_bias,output,output_bias,sink,router,router_bias;
    Storage gate,down,gate_bias,down_bias;
};
struct Card {
    Shard part;
    int id,cc,index,groups,q,g,rows,width,vocab;
    std::unique_ptr<TensorLayer[]> layers;
    Storage tables,words,norm,slots,freq;
    Storage workspace,prompt,cursor,winner,offsets,residual,packet,attention_out,projection,attention_parts,
            activations,partial,sum,scores,logits,tiles;
    uint64_t weights=0,cache=0,scratch=0,expanded=0,converted=0;
    p60::weights::Counts counters{};
    float *returns=nullptr,*receipt=nullptr;
    const unsigned *input_page=nullptr;
    language::Best *votes=nullptr;
    explicit Card(Shard x,int rank,const Shape &s):
        part(x),id(x.device.id),cc(x.device.cc),index(rank),groups(x.group.size),
        q(s.mixer(0).query_row(groups)),g(s.mixer(0).kv_row(groups)),rows(q+2*g),width(x.channel.size),vocab(x.word.size),
        layers(std::make_unique<TensorLayer[]>(s.layers)){}
    void allocate(Storage &a,size_t count,bool parameter=false){
        a.reserve(id,count);(parameter?weights:scratch)+=count;
    }
    void init(const Shape &s,const language::Request &request,const Assignment &place,
              Storage &reply,Storage &vote,Storage &inbox){
        const int h=s.H;
        workspace.materialize(id,part.decode,{&packet,&attention_out,&projection,&attention_parts,
                 &freq,&activations,&partial,&sum,&logits,&tiles,&residual,&scores,&slots,
                 &prompt,&offsets,&cursor,&winner});
        scratch+=part.decode.bytes;
        if(!index){
            require(prompt.bytes==request.prompt.size()*4,"prompt extent differs from assignment");
            prompt.put(request.prompt.data(),prompt.bytes);
            check(cudaMemset(cursor.p,0,4));
            std::vector<int> cuts;
            for(auto &x:place.cut)cuts.push_back(x.word.start);
            cuts.push_back(s.vocab);
            require(offsets.bytes==4*cuts.size() && slots.bytes==sizeof(Slot)*place.slots.size(),"topology bindings");
            offsets.put(cuts.data(),offsets.bytes);

            check(cudaHostGetDevicePointer(&returns,reply.p,0));
        }
        if(slots.bytes){
            require(slots.bytes==sizeof(Slot)*place.slots.size(),"rank map extent");
            slots.put(place.slots.data(),slots.bytes);
        }
        if(index){
            unsigned *mapped=nullptr;
            check(cudaHostGetDevicePointer(&mapped,inbox.p,0));input_page=mapped;
            check(cudaHostGetDevicePointer(&receipt,reply.p,0));receipt+=(index-1)*h;
        }
        check(cudaHostGetDevicePointer(&votes,vote.p,0));
        if(g){
            attention::Rotation r{s.theta,s.factor,s.initial,s.fast,s.slow};
            auto inv=r.frequencies(s.D);
            require(inv.size()*sizeof(float)==freq.bytes,"rotary table extent");
            freq.put(inv.data(),freq.bytes);
        }
    }
    void upload(const Shape &s,const Catalog &source,bool channels){
        const int h=s.H,i=s.I,begin=part.channel.start,n=part.expert.size,e0=part.expert.start;
        const auto layout=s.mixer(0);
        const int kg=layout.kv_row(part.group.start),q0=layout.query_row(part.group.start);
        p60::weights::Uploader u(id);
        const p60::weights::ExpertSlice experts(FeedSpec::routed(s.mlp(),WeightEncoding::MXFP4),e0,n,begin,width);
        auto vector=[&](Storage &a,int layer,const std::string &name,int full,int start,int count){
            require(start>=0 && start+count<=full,"parameter slice");
            allocate(a,size_t(count)*4,true);
            u.bf(a.get<float>(),source.get(layer,name,"BF16",2ull*full)+2ull*start,1,count,count);
        };
        auto matrix=[&](Storage &a,int l,const std::string &name,int total,int cols,
                        int start,int size,int x0,int len){
            require(start>=0 && start+size<=total,"parameter rows");
            allocate(a,2ull*size*len,true);
            const auto *data=source.get(l,name,"BF16",2ull*total*cols)+size_t(start)*cols*2;
            u.bf(a.get<half>(),data,size,cols,len,x0);
        };
        if(index==0){
            matrix(tables,-1,"embedding",s.vocab,h,0,s.vocab,0,h);
            vector(norm,-1,"vocab_norm",h,0,h);
        }
        matrix(words,-1,"vocab_output",s.vocab,h,part.word.start,part.word.size,0,h);
        for(int l=0;l<s.layers;++l){
            auto &a=layers[l];
            if(!index || part.fold.local){
                vector(a.pre,l,"pre",h,0,h);vector(a.post,l,"post",h,0,h);
                matrix(a.router,l,"router",s.E,h,0,s.E,0,h);
                vector(a.router_bias,l,"router_bias",s.E,0,s.E);
                vector(a.output_bias,l,"o_bias",h,0,h);
            }
            if(g){
                allocate(a.qkv,2ull*rows*h,true);allocate(a.qkv_bias,4ull*rows,true);
                auto load=[&](std::string name,int count,int full,int first,int dest){
                    auto *p=source.get(l,name,"BF16",2ull*full*h)+2ull*first*h;
                    u.bf(a.qkv.get<half>()+size_t(dest)*h,p,count,h,h);
                    u.bf(a.qkv_bias.get<float>()+dest,source.get(l,name+"_bias","BF16",2ull*full)+2*first,1,count,count);
                };
                load("q",q,s.head_width(),q0,0);
                load("k",g,s.kv_width(),kg,q);
                load("v",g,s.kv_width(),kg,q+g);
                vector(a.sink,l,"sink",s.Q,q0/s.D,q/s.D);
                matrix(a.output,l,"o",h,s.head_width(),0,h,q0,q);
                a.kv.reserve(id,s.mixer(l).partition(groups).history());cache+=a.kv.backing.bytes;
                if(part.local_window.covers(s.windows[l]) || part.local_window.full(l,s.windows[l])){
                    // The ordinary query-group slices and decoding rings
                    // remain intact. Pack a second projection by source
                    // group so each FP32 output dot has its old extent.
                    auto &r=a.local;
                    const int all=s.head_width(),kv=s.kv_width(),nrows=all+2*kv;
                    allocate(r.qkv,2ull*nrows*h,true);allocate(r.bias,4ull*nrows,true);
                    auto whole=[&](const std::string &key,int start,int n){
                        u.bf(r.qkv.get<half>()+size_t(start)*h,source.get(l,key,"BF16",2ull*n*h),n,h,h);
                        u.bf(r.bias.get<float>()+start,source.get(l,key+"_bias","BF16",2ull*n),1,n,n);
                    };
                    whole("q",0,all);whole("k",all,kv);whole("v",all+kv,kv);
                    allocate(r.output,2ull*h*all,true);
                    const auto *weight=source.get(l,"o","BF16",2ull*h*all);
                    for(int j=0;j<part.local_window.participants;++j)
                        u.bf(r.output.get<half>()+size_t(j)*h*q,weight,h,all,q,j*q);
                    vector(r.sink,l,"sink",s.Q,0,s.Q);
                }
            }
            const size_t paired_rows=2ull*i,gw=paired_rows*h;
            const auto *gb=source.get(l,"gate_up_blocks","U8",s.E*gw/2);
            const auto *gs=source.get(l,"gate_up_scales","U8",s.E*gw/32);
            const auto *bias=source.get(l,"gate_up_bias","BF16",s.E*paired_rows*2);
            const auto slice=experts.up(0,true);
            allocate(a.gate,n*slice.bytes(),true);
            allocate(a.gate_bias,8ull*n*width,true);
            auto *gate=a.gate.get<half>();
            for(int j=0;j<n;++j)
                u.expand(gate+j*slice.elements(),gb,gs,experts.up(j,true));
            u.bf(a.gate_bias.get<float>(),bias+e0*paired_rows*2,n,int(paired_rows),2*width,2*begin);
            const size_t ne=size_t(s.E)*i*h;
            const auto *db=source.get(l,"down_blocks","U8",ne/2);
            const auto *ds=source.get(l,"down_scales","U8",ne/32);
            const auto output=experts.down(0,true);
            allocate(a.down,output.bytes(),true);
            u.expand(a.down.get<half>(),db,ds,output);
            if(!index || !channels)vector(a.down_bias,l,"down_bias",s.E*h,e0*h,n*h);
        }
        counters=u.finish();expanded=u.total;converted=u.other;
    }
};
}} // p60::tensor

