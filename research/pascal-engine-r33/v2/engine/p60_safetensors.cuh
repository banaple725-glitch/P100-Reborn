#pragma once
#include "p60_kv.cuh"
#include "p60_mapped_file.hpp"
#include <iostream>
#include "p60_weight_load.cuh"

namespace p60 { namespace tensor {
struct Shape {
    int layers,H,I,E,K,Q,G,D,capacity,vocab;
    float epsilon,theta,factor,initial,fast,slow,alpha,limit,offset;
    std::vector<int> windows;
    MixerSpec mixer(int layer)const{
        return {MixerSpec::dense_kind(Q,G),Q,G,D,capacity,1.f/std::sqrt(float(D)),windows.at(layer),true};
    }
    int head_width()const{return mixer(0).query_row(G);}
    int kv_width()const{return mixer(0).kv_row(G);}
    int tokens(int i)const{return mixer(i).history().slots();}
    LayerSpec mlp()const{
        LayerSpec l;
        l.hidden=H;l.intermediate=I;l.route.experts=E;l.route.k=K;
        l.route.score=Score::RawThenSoftmax;l.route.post=Post::Softmax;
        l.activation=Act::ShiftedGLU;l.gate={alpha,limit,offset};
        l.validate();
        return l;
    }
};
class Catalog {
    struct Part {const unsigned char *data;std::string kind;size_t size;};
    std::map<std::string,std::unique_ptr<MappedFile>> shards;
    std::map<std::pair<int,std::string>,Part> entries;
public:
    Shape shape{};
    Catalog(const std::string &dir,const std::string &table){
        std::ifstream f(table);
        std::string type;
        auto &s=shape;
        f>>type>>s.layers>>s.H>>s.I>>s.E>>s.K>>s.Q>>s.G>>s.D>>s.capacity>>s.vocab
         >>s.epsilon>>s.theta>>s.factor>>s.initial>>s.fast>>s.slow>>s.alpha>>s.limit>>s.offset;
        require(f && type=="p60-bank-v2" && s.layers>0 && s.layers<=128 && s.H>0 && s.I>0 &&
          s.H%32==0 && s.I%32==0 && s.E>0 && s.K==4 && s.K<=s.E && s.G>0 && s.Q==8*s.G &&
          s.D==64 && s.capacity>0 && s.vocab>0 && s.epsilon>0 && s.theta>1 && s.factor>=1 &&
          s.initial>0 && s.fast>s.slow && s.slow>0 && s.alpha>0 && s.limit>0,"tensor decoder geometry");
        s.windows.resize(s.layers);
        for(int &w:s.windows)require(bool(f>>w) && w>=0,"window metadata");
        int layer;
        std::string role,file,kind;
        size_t offset,bytes;
        while(f>>layer){
            require(bool(f>>role>>file>>kind>>offset>>bytes) && layer>=-1 && layer<s.layers &&
                    file.find('/')==std::string::npos && file.find("..")==std::string::npos,"tensor record");
            auto &src=shards[file];
            if(!src)src=std::make_unique<MappedFile>(dir+"/"+file);
            require(entries.emplace(std::make_pair(layer,role),Part{src->view(offset,bytes),kind,bytes}).second,
                "duplicate tensor role");
        }
        require(f.eof(),"weight index");
    }
    const unsigned char *get(int i,const std::string &role,const char *kind,size_t bytes)const{
        const auto &t=entries.at({i,role});
        if(t.kind!=kind || t.size!=bytes)throw std::runtime_error("tensor extent "+role+" at "+std::to_string(i));
        return t.data;
    }
};

}} // p60::tensor
