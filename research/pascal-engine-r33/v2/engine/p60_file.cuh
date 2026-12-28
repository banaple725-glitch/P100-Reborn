#pragma once
#include "p60_executor.cuh"
#include "p60_weight_rows.hpp"
#include <map>
namespace p60 {
// Shape-verified ranges. Only one ordinary expert and the shared parameters are
// staged in CPU memory at a time. No CPU matrix participates in step().
class FileBank {
    struct Range {Scalar type;uint64_t offset,size;};
    std::map<std::string,Range> sections;
    std::ifstream file;
    std::vector<half> shared,router16,gate16;
    std::vector<float> bias,router32,gate32;
    LayerSpec m;
    int layer_index=-1;
    FeedKind family=FeedKind::Routed;
    const Range &get(const std::string&role,Scalar type,uint64_t bytes)const{
        const auto &part=sections.at(role);
        require(part.type==type && part.size==bytes,"incompatible matrix section");
        return part;
    }
    void load(const Range &part,void *dst,uint64_t bytes,uint64_t off=0){
        require(dst && off<=part.size && bytes<=part.size-off,"weight read out of range");
        file.seekg(part.offset+off);
        require(bool(file.read(static_cast<char *>(dst),bytes)),"weight read failed");
    }
    void vector(const std::string&role,Scalar &t,size_t n,std::vector<half>&h,std::vector<float>&f){
        t=sections.at(role).type;
        const auto &p=get(role,t,n*m.item(t));
        if(t==Scalar::F16){h.resize(n);load(p,h.data(),p.size);}
        else {f.resize(n);load(p,f.data(),p.size);}
    }
    void upload(const Bank&b,Storage&dest,const std::vector<int>*logical=nullptr){
        const uint64_t step=uint64_t(m.intermediate)*m.hidden,bytes=2*step;
        const weights::ExpertSlice plan(FeedSpec::routed(m),b.begin,b.count,0,m.intermediate,logical);
        require(dest.d==b.device && dest.bytes==b.bytes && b.bytes==plan.resident(),"bank placement");
        const uint64_t volume=m.route.experts*bytes;
        const auto &down=get("down",Scalar::F16,volume);
        const bool paired=sections.count("gate_up");
        const auto &gate=get(paired?"gate_up":"gate",Scalar::F16,paired?2*volume:volume);
        const auto &up=paired?gate:get("up",Scalar::F16,volume);
        std::vector<half> block(3*step);
        for(int j=0;j<b.count;++j){
            auto upper=plan.up(j,paired,paired),lower=plan.down(j);
            load(gate,block.data(),upper.bytes(),2*upper.offset);
            if(!paired)load(up,block.data()+step,upper.bytes(),2*upper.offset);
            load(down,block.data()+2*step,lower.bytes(),2*lower.offset);
            dest.put(block.data(),3*bytes,j*3*bytes);
        }
    }
public:
    FileBank(const std::string &model,const std::string &map):file(model,std::ios::binary|std::ios::ate){
        uint64_t extent=0;
        std::string schema,arithmetic,activation,fn,post,rule,group;
        std::ifstream input(map);
        auto &r=m.route;
        input>>schema>>arithmetic>>extent>>layer_index>>m.hidden>>m.intermediate>>m.shared_width>>m.shared_sigmoid>>activation;
        require(input && file && uint64_t(file.tellg())==extent && layer_index>=0,"invalid map or file size");
        m.activation=std::map<std::string,Act>{{"silu",Act::Silu},{"gelu_erf",Act::GeluErf},{"relu",Act::Relu}}.at(activation);
        if(schema=="p60-dense-v1"){
            require((arithmetic=="linear" || arithmetic=="gated") && !m.shared_width && !m.shared_sigmoid,
                    "invalid dense layout");
            family=arithmetic=="gated"?FeedKind::Gated:FeedKind::Linear;
            (void)dense_spec();
        }else{
            require(schema=="p60-bank-v1" &&
                    (arithmetic=="WarpF32" || arithmetic=="PackedRouted" || arithmetic=="NativeStep"),"invalid bank schema");
            input>>r.experts>>r.k>>fn>>post>>r.scale>>r.clamp>>r.denominator_bias>>rule>>r.groups>>r.keep>>group>>r.selection_bias;
            require(bool(input),"invalid route descriptor");
            m.packed_routed=arithmetic!="WarpF32";
            r.score=std::map<std::string,Score>{{"softmax",Score::Softmax},{"sigmoid",Score::Sigmoid},{"identity",Score::RawThenSoftmax}}.at(fn);
            r.post=std::map<std::string,Post>{{"none",Post::None},{"sum",Post::Sum},{"softmax",Post::Softmax}}.at(post);
            r.group=std::map<std::string,Group>{{"none",Group::Disabled},{"max",Group::Max},{"sum_best_two",Group::SumBestTwo}}.at(group);
            r.tie=std::map<std::string,Tie>{{"lower_id",Tie::LowerId},{"higher_id",Tie::HigherId}}.at(rule);
            m.validate();
        }
        std::string name,t;
        while(input>>name){
            uint64_t off=0,bytes=0;
            input>>t>>off>>bytes;
            require(input && (t=="f16" || t=="f32") && bytes && off<=extent && bytes<=extent-off &&
                !sections.count(name),"invalid tensor range");
            for(auto &item:sections){
                const auto &p=item.second;
                require(p.offset+p.size<=off || off+bytes<=p.offset,"overlapping weights");
            }
            sections.emplace(name,Range{t=="f32"?Scalar::F32:Scalar::F16,off,bytes});
        }
        require(input.eof(),"incomplete tensor map");
        if(is_dense())return;
        vector("router",m.router,size_t(m.hidden)*r.experts,router16,router32);
        if(m.shared_sigmoid)vector("shared_gate",m.shared_gate,m.hidden,gate16,gate32);
        m.native_branches=arithmetic=="NativeStep";
        if(m.native_branches)m.validate();
        if(r.selection_bias){
            bias.resize(r.experts);
            load(get("selection_bias",Scalar::F32,bias.size()*4),bias.data(),bias.size()*4);
        }
        if(m.shared_width){
            const auto n=size_t(m.shared_width)*m.hidden;
            shared.resize(3*n);
            size_t off=0;
            for(const char *role:{"shared_act","shared_up","shared_down"}){
                load(get(role,Scalar::F16,2*n),shared.data()+off,2*n);off+=n;
            }
        }
    }
    const LayerSpec &spec()const{return m;}
    bool is_dense()const{return family!=FeedKind::Routed;}
    FeedSpec feed()const{return is_dense()?dense_spec():FeedSpec::routed(m);}
    FeedSpec dense_spec()const{
        require(is_dense(),"expected a dense FFN");
        return FeedSpec::dense(m.hidden,m.intermediate,m.activation,family==FeedKind::Gated,WeightEncoding::F16);
    }
    void fill_dense(Storage &dest){
        const auto spec=dense_spec();
        require(dest.bytes==spec.resident_matrices(),"dense parameters");
        const size_t per=size_t(m.hidden)*m.intermediate*2;
        bool gated=family==FeedKind::Gated;
        size_t offset=0;
        std::vector<char> page(std::min<size_t>(16u<<20,per));
        auto upload_dense=[&](const char *name,size_t bytes){
            const auto &r=get(name,Scalar::F16,bytes);
            for(size_t a=0;a<bytes;a+=page.size()){
                size_t n=std::min<size_t>(page.size(),bytes-a);
                load(r,page.data(),n,a);dest.put(page.data(),n,offset+a);
            }
            offset+=bytes;
        };
        if(gated && sections.count("gate_up"))upload_dense("gate_up",2*per);
        else{
            if(gated)upload_dense("gate",per);
            upload_dense("up",per);
        }
        upload_dense("down",per);
    }
    int index()const{return layer_index;}
    template<class T>std::vector<T> read_tensor(const std::string &role,Scalar kind,size_t count){
        require(sizeof(T)==LayerSpec::item(kind) && count>0 && count<=SIZE_MAX/sizeof(T),"weight shape");
        const size_t bytes=count*sizeof(T);
        auto &part=get(role,kind,bytes);
        std::vector<T> values(count);
        load(part,values.data(),bytes);
        return values;
    }
    void put_range(const std::string &role,Scalar kind,uint64_t total,uint64_t offset,Storage &buffer){
        const auto &range=get(role,kind,total);
        require(offset<=total && buffer.bytes<=total-offset,"dense shard read range");
        std::vector<char> page(std::min<size_t>(16u<<20,buffer.bytes));
        for(size_t at=0;at<buffer.bytes;at+=page.size()){
            const size_t n=std::min(page.size(),buffer.bytes-at);
            load(range,page.data(),n,offset+at);
            buffer.put(page.data(),n,at);
        }
    }
    void put_tensor(const std::string &role,Scalar kind,Storage &buffer){
        auto &part=get(role,kind,buffer.bytes);
        std::vector<char> staging(buffer.bytes);
        load(part,staging.data(),buffer.bytes);
        buffer.put(staging.data(),buffer.bytes);
    }
    Source view(){
        Source v;
        if(is_dense()){
            v.kind=family;
            v.fill_fixed=[this](Storage &target){fill_dense(target);};
            return v;
        }
        if(!router16.empty())v.router=router16.data();
        if(!router32.empty())v.router_f32=router32.data();
        if(!gate16.empty())v.shared_gate=gate16.data();
        if(!gate32.empty())v.shared_gate_f32=gate32.data();
        if(!bias.empty())v.selection_bias=bias.data();
        if(!shared.empty())v.shared=shared.data();
        v.fill=[this](const Bank&b,Storage&d){upload(b,d);};
        v.fill_indexed=[this](const Bank&b,Storage&d,const std::vector<int>&ids){upload(b,d,&ids);};
        return v;
    }
    // Input for a standalone component demonstration, independent of all inference prompts.
    std::vector<float> embedding(unsigned row){
        auto &p=sections.at("embedding");const size_t n=m.hidden;
        require(p.type==Scalar::F16 && p.size%(2*n)==0 && row<p.size/(2*n),"embedding row");
        std::vector<half> scratch(n);std::vector<float> result(n);
        load(p,scratch.data(),2*n,row*2*n);
        for(size_t i=0;i<n;++i)result[i]=__half2float(scratch[i]);
        return result;
    }
};
} // namespace p60

