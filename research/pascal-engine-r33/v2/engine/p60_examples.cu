// Small, explicit semantic examples for geometries not present in the two full models.
// Compile this translation unit with CUDA 12.6, sm_60/sm_61 and no fast-math.
#include "p60_executor.cuh"
#include "p60_block.cuh"
#include <iostream>
#include <numeric>
#include <random>
#include <iomanip>
#include <filesystem>
using namespace p60;
namespace {
std::mt19937 rng(283479);
float rnd(){return std::uniform_real_distribution<float>(-.13f,.13f)(rng);}
std::vector<half> weights(size_t n){
    std::vector<half>w(n);
    for(auto &x:w)x=__float2half(rnd());
    return w;
}
template<class T>std::vector<T> readback(const T *p,size_t n){
    std::vector<T> y(n);
    check(cudaMemcpy(y.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));return y;
}
float dot32(const half *w,const float *x,int n){
    float z[32]={};
    for(int j=0;j<n;++j)z[j%32]=std::fma(__half2float(w[j]),x[j],z[j%32]);
    for(int step=16;step>0;step/=2)for(int j=0;j<step;++j)z[j]+=z[j+step];
    return z[0];
}
float activation(float v,Act a){
    if(a==Act::Silu)return v/(1.f+std::exp(-v));
    if(a==Act::GeluErf)return .5f*v*(1.f+std::erf(v*.7071067811865475244f));
    return std::max(0.f,v);
}
struct Params {
    LayerSpec m;
    std::vector<half>w,router,shared,gate;
    std::vector<float>bias,src;
    Params(LayerSpec s,bool tie):m(s),w(weights(m.bank_bytes(m.intermediate)/2*m.route.experts)),
       router(weights(size_t(m.hidden)*m.route.experts)),shared(weights(m.bank_bytes(m.shared_width)/2)),
       gate(weights(m.shared_sigmoid?m.hidden:0)),bias(m.route.selection_bias?m.route.experts:0),src(m.hidden){
        if(tie)std::fill(router.begin(),router.end(),__float2half(0.f));
        for(auto &a:bias)a=roundf(rnd()*30)*.01f;
        for(auto &a:src)a=rnd();
    }
    Source view(){
        return {router.data(),bias.empty()?nullptr:bias.data(),shared.empty()?nullptr:shared.data(),
            gate.empty()?nullptr:gate.data(),[this](const Bank&b,Storage &st){
                st.put(w.data()+m.bank_bytes(m.intermediate)/2*b.begin,b.bytes);
            }};
    }
    std::vector<std::pair<int,float>> sorted(){
        auto s=m.route;int e=s.experts;
        std::vector<float> y(e);
        for(int j=0;j<e;++j)y[j]=dot32(router.data()+j*m.hidden,src.data(),m.hidden);
        auto soft=[](std::vector<float>&v){
            float mx=*std::max_element(v.begin(),v.end()),sum=0;
            for(auto &x:v){x=std::exp(x-mx);sum+=x;}
            for(auto &x:v)x/=sum;
        };
        if(s.score==Score::Softmax)soft(y);
        if(s.score==Score::Sigmoid)for(auto &v:y)v=1.f/(1.f+std::exp(-v));
        auto key=y;for(int j=0;j<int(bias.size());++j)key[j]+=bias[j];
        auto indices=[&](const std::vector<float>&v){
            std::vector<int>a(v.size());std::iota(a.begin(),a.end(),0);
            std::sort(a.begin(),a.end(),[&](int i,int j){
                return v[i]==v[j]?(s.tie==Tie::LowerId?i<j:i>j):v[i]>v[j];
            });return a;
        };
        std::vector<int> keep(e,1);
        if(s.groups){
            int len=e/s.groups;
            std::vector<float> group_score(s.groups);
            for(int g=0;g<s.groups;++g){
                std::vector<float> seg(key.begin()+g*len,key.begin()+(g+1)*len);
                std::sort(seg.begin(),seg.end(),std::greater<float>());
                group_score[g]=seg[0]+(s.group==Group::SumBestTwo?seg[1]:0.f);
            }
            auto order=indices(group_score);
            for(int g=s.keep;g<s.groups;++g)std::fill_n(keep.begin()+order[g]*len,len,0);
        }
        std::vector<int> ids;
        std::vector<float> values;
        for(int j:indices(key))if(keep[j] && int(ids.size())<s.k){ids.push_back(j);values.push_back(y[j]);}
        if(s.post==Post::Softmax)soft(values);
        if(s.post==Post::Sum){
            float den=std::max(s.clamp,std::accumulate(values.begin(),values.end(),0.f))+s.denominator_bias;
            for(auto &v:values)v/=den;
        }
        std::vector<std::pair<int,float>> result;
        for(int r=0;r<s.k;++r)result.push_back({ids[r],s.scale*values[r]});
        return result;
    }
    std::vector<float> reference(const std::vector<std::pair<int,float>>&sel){
        const int h=m.hidden,I=m.intermediate;
        std::vector<float> out(h,0);
        auto add=[&](const half *b,int width,float alpha){
            std::vector<float> tmp(width);
            for(int i=0;i<width;++i){
                float g=dot32(b+i*h,src.data(),h),u=dot32(b+(i+width)*h,src.data(),h);
                tmp[i]=activation(g,m.activation)*u;
            }
            for(int i=0;i<h;++i)out[i]+=alpha*dot32(b+(2*h+i)*width,tmp.data(),width);
        };
        for(auto item:sel)add(w.data()+item.first*size_t(I)*h*3,I,item.second);
        if(m.shared_width)add(shared.data(),m.shared_width,gate.empty()?1.f:1.f/(1.f+std::exp(-dot32(gate.data(),src.data(),h))));
        return out;
    }
};
double distance(const std::vector<float>&a,const std::vector<float>&b){
    double err=0;require(a.size()==b.size(),"output extent");
    for(size_t i=0;i<a.size();++i){
        require(std::isfinite(a[i])&&std::isfinite(b[i]),"non-finite result");
        err=std::max(err,double(std::abs(a[i]-b[i])));
    }
    return err;
}
void run_layer(std::string dir,std::string name,LayerSpec spec,int devices,bool graphs,bool ties,Registry &reg,ReturnPolicy policy=ReturnPolicy::Individual){
    std::vector<Device> cards;
    for(int d=0;d<devices;++d){
        // Estimates are planner inputs only. Reserve space for stream/graph allocations.
        cards.push_back(query({d,64ull<<20,0,420000,10000,2.0}));
    }
    Params all(spec,ties);
    check(cudaSetDevice(0));
    ExpertExecutor ex(spec,0,cards,all.view(),reg,graphs,policy);
    std::ofstream dump(dir+"/"+name+".plan");
    for(const auto &b:cards)dump<<"device "<<b.id<<" root="<<b.root<<" numa="<<b.numa<<" free="<<b.free<<" total="<<b.total<<" reserved="<<b.reserved<<"\n";
    for(const auto &b:ex.placement().placement.banks)dump<<"bank "<<b.device<<" begin="<<b.begin<<" count="<<b.count<<" fp16_bytes="<<b.bytes<<" estimated_us="<<b.estimated_us<<"\n";
    ex.program().dump(dump);dump.close();
    double err=0,werr=0;
    std::set<int> visited;
    std::vector<int> previous;
    int changed=0;
    for(int repeat=0;repeat<3;++repeat){
        if(repeat)for(auto &z:all.src)z=rnd();
        check(cudaMemcpyAsync(ex.x(),all.src.data(),spec.page(),cudaMemcpyHostToDevice,ex.stream()));
        ex.step();ex.synchronize();
        auto got=readback(ex.selected(),spec.route.k);
        auto y=readback(ex.y(),spec.hidden);
        auto expected=all.sorted();
        auto reference=all.reference(expected);
        std::vector<int> ids;
        for(int r=0;r<spec.route.k;++r){
            require(expected[r].first==got[r].id,"expert order");
            auto slot=ex.placement().placement.address[got[r].id];
            require(slot.local==got[r].slot.local && slot.device==got[r].slot.device &&
                    slot.byte_offset==got[r].slot.byte_offset,"expert bank offset");
            visited.insert(slot.device);ids.push_back(got[r].id);
            require(std::isfinite(got[r].weight),"invalid expert weight");
            werr=std::max(werr,double(std::abs(got[r].weight-expected[r].second)));
        }
        if(repeat && ids!=previous)++changed;
        previous=std::move(ids);
        err=std::max(err,distance(y,reference));
    }
    auto &segs=ex.program().segments;
    int captured=std::count_if(segs.begin(),segs.end(),[](const Segment &x){return x.captured;});
    std::cout<<"instance "<<name<<" H="<<spec.hidden<<" I="<<spec.intermediate<<" E="<<spec.route.experts
         <<" K="<<spec.route.k<<" shared="<<spec.shared_width<<" banks="<<ex.placement().placement.banks.size()
         <<" devices_selected="<<visited.size()<<" id_changes="<<changed<<" segments="<<segs.size()
         <<" graph="<<captured<<" pinned="<<ex.placement().memory.pinned
         <<" ordered_ids_equal=1 max_weight_abs="<<werr<<" max_output_abs="<<err<<std::endl;
}
void tune(std::string dir,Registry &registry,int width,int n){
    Lane lane(0);
    auto w=weights(size_t(n)*width);
    std::vector<float> x(width);for(auto &a:x)a=rnd();
    Storage W,X,Y;
    W.reserve(0,w.size()*2);X.reserve(0,width*4);Y.reserve(0,n*4);
    W.put(w.data(),W.bytes);X.put(x.data(),X.bytes);
    Key key;key.cc=active_capability();key.op=Op::Logits;key.columns=key.ld=width;key.rows=key.experts=n;key.k=n==256?8:6;
    key.align=16;key.shards=1;
    std::vector<float> ref;
    auto call=[&](Choice c){gemv(key,c,W.get<half>(),X.get<float>(),Y.get<float>(),lane.stream);};
    for(auto kind:{Kernel::Warp,Kernel::WarpPair,Kernel::WarpStreamPtx}){
        if(kind==Kernel::WarpPair && lookup(key).impl!=kind)continue;
        for(int block:{64,128,256}){
            Choice cfg{kind,block,0};
            call(cfg);check(cudaStreamSynchronize(lane.stream));
            auto value=readback(Y.get<float>(),n);
            if(ref.empty()){
                for(int j=0;j<n;++j)ref.push_back(dot32(w.data()+j*width,x.data(),width));
            }
            require(std::memcmp(value.data(),ref.data(),Y.bytes)==0,"projection order");
            cudaEvent_t a,b;check(cudaEventCreate(&a));check(cudaEventCreate(&b));
            check(cudaEventRecord(a,lane.stream));
            for(int j=0;j<128;++j)call(cfg);
            check(cudaEventRecord(b,lane.stream));check(cudaEventSynchronize(b));
            float ms;check(cudaEventElapsedTime(&ms,a,b));check(cudaEventDestroy(a));check(cudaEventDestroy(b));
            double us=ms*1000./128;
            registry.add(key,cfg,us);
            std::cout<<"offline "<<key.identity()<<" kernel="<<int(kind)<<" block="<<block<<" us="<<us<<" exact=1\n";
        }
    }
    registry.save(dir+"/best.tsv");
    Registry disk;disk.load(dir+"/best.tsv");
    Choice c=disk.bind(key);call(c);check(cudaStreamSynchronize(lane.stream));
    std::cout<<"selected "<<key.identity()<<" kernel="<<int(c.impl)<<" block="<<c.threads<<" source=disk\n";
}
void attention_case(Attention type,int heads,int kv,int d){
    MixerSpec m{type,heads,kv,d,32,1.f/std::sqrt(float(d))};
    Mixer attn(m);Lane lane(0);
    Storage q,keys,values,kv_data,score,out;
    q.reserve(0,heads*d*4);keys.reserve(0,m.length*kv*d*2);values.reserve(0,keys.bytes);
    kv_data.reserve(0,2*kv*d*4);score.reserve(0,m.workspace());out.reserve(0,q.bytes);
    AttentionIO args={q.get<float>(),kv_data.get<float>(),kv_data.get<float>(kv*d*4),keys.get<half>(),values.get<half>(),
                       score.get<float>(),out.get<float>(),score.bytes};
    std::vector<float> Q(heads*d),data(2*kv*d);
    std::vector<half> K,V;
    double error=0;
    for(int p=0;p<13;++p){
        for(auto &z:Q)z=rnd();for(auto &z:data)z=rnd();
        q.put(Q.data(),q.bytes);kv_data.put(data.data(),kv_data.bytes);
        for(int j=0;j<kv*d;++j){K.push_back(__float2half(data[j]));V.push_back(__float2half(data[j+kv*d]));}
        attn.step(args,p,lane.stream);check(cudaStreamSynchronize(lane.stream));
        auto y=readback(out.get<float>(),heads*d);
        std::vector<float> ref(heads*d,0);
        for(int j=0;j<heads;++j){
            int r=j/(heads/kv);
            std::vector<float> scores(p+1);
            float den=0;
            for(int t=0;t<=p;++t){scores[t]=std::exp(m.scale*dot32(K.data()+(t*kv+r)*d,Q.data()+j*d,d));den+=scores[t];}
            for(int t=0;t<=p;++t)for(int c=0;c<d;++c)ref[j*d+c]+=scores[t]/den*__half2float(V[(t*kv+r)*d+c]);
        }
        error=std::max(error,distance(ref,y));
    }
    std::cout<<"attention type="<<int(type)<<" queries="<<heads<<" kv="<<kv<<" d="<<d<<" valid=13 max_output_abs="<<error<<"\n";
}
void state_case(){
    MixerSpec m{Attention::GDN,32,16,128,1,1.f/std::sqrt(128.f)};
    Mixer g(m);Lane lane(0);
    std::vector<float> x(2048*2+4096+64),s(4096*128);
    for(auto &v:x)v=rnd();for(auto &v:s)v=rnd();
    Storage state,data,y;data.reserve(0,x.size()*4);state.reserve(0,s.size()*4);y.reserve(0,4096*4);
    data.put(x.data(),data.bytes);state.put(s.data(),state.bytes);
    auto f=data.get<float>();
    StateIO args{(float2*)f,(float2*)(f+2048),f+4096,f+8192,f+8224,state.get<float2>(),state.get<float2>(),y.get<float>()};
    double err=0,se=0;
    for(int step=0;step<2;++step){
        g.step(args,lane.stream);check(cudaStreamSynchronize(lane.stream));
        std::vector<float> ref(4096);
        for(int d=0;d<4096;++d){
            int head=d/128,base=(head%16)*128;
            float *row=s.data()+d*128;
            float decay=std::exp(x[8192+head]);
            auto product=[&](const float *a){
                float z[8]={};
                for(int j=0;j<128;++j)z[j%8]=std::fma(row[j],a[j],z[j%8]);
                for(int t=4;t;t>>=1)for(int j=0;j<t;++j)z[j]+=z[j+t];
                return z[0];
            };
            float delta=std::fma(-decay,product(&x[2048+base]),x[4096+d])*x[8224+head];
            for(int j=0;j<128;++j)row[j]=std::fma(decay,row[j],x[2048+base+j]*delta);
            ref[d]=product(&x[base])*m.scale;
        }
        err=std::max(err,distance(readback(y.get<float>(),4096),ref));
        se=std::max(se,distance(readback(state.get<float>(),s.size()),s));
    }
    std::cout<<"state GDN steps=2 max_output_abs="<<err<<" max_state_abs="<<se<<std::endl;
}
#include "p60_block_example.cuh"
} // namespace
int main(int argc,char **argv){
    try{
        const bool bound=argc==3 && std::string(argv[2])=="--block";
        const bool ranked=argc==3 && std::string(argv[2])=="--ranked";require(argc==2 || ranked || bound,"usage: p60_examples directory [--ranked|--block]");std::string dir=argv[1];
        std::filesystem::create_directories(dir);
        check(cudaSetDevice(0));capability(0);
        Registry r;std::cout<<std::setprecision(9);
        RouteSpec b;b.experts=48;b.k=8;b.score=Score::Sigmoid;b.post=Post::Sum;b.groups=8;b.keep=3;
        b.group=Group::SumBestTwo;b.selection_bias=true;b.scale=1.7f;b.clamp=1.e-6f;
        if(bound){block_example(dir,r,b);return 0;}
        if(ranked){
            run_layer(dir,"grouped-ranked",{1024,512,384,true,Act::Silu,b},3,true,false,r,ReturnPolicy::RankedCopy);
            return 0;
        }
        if(!std::filesystem::exists(dir+"/best.tsv")){tune(dir,r,1024,24);tune(dir,r,2048,256);}
        else r.load(dir+"/best.tsv");
        RouteSpec a;a.experts=24;a.k=6;a.scale=.75f;
        run_layer(dir,"normalized",{1024,384,256,true,Act::Silu,a},1,true,false,r);
        run_layer(dir,"grouped",{1024,512,384,true,Act::Silu,b},3,true,false,r);
        RouteSpec c;c.experts=12;c.k=3;c.score=Score::RawThenSoftmax;c.post=Post::Softmax;
        c.group=Group::Max;c.groups=4;c.keep=2;c.tie=Tie::HigherId;
        run_layer(dir,"tied-post",{129,73,0,false,Act::GeluErf,c},1,false,true,r);
        RouteSpec d;d.experts=320;d.k=4;d.score=Score::Sigmoid;d.post=Post::None;
        run_layer(dir,"wide",{193,103,37,false,Act::Relu,d},1,true,false,r);
        attention_case(Attention::MHA,4,4,64);attention_case(Attention::GQA,8,2,128);attention_case(Attention::MQA,6,1,96);
        state_case();
        return 0;
    }catch(std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
}

