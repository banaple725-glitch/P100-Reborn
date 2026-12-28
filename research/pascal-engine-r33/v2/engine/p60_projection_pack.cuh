#pragma once
#include "p60_row_shards.cuh"
#include <initializer_list>
namespace p60 { namespace text {
// Several row-major matrices share the exact same WarpF32 input. Copy
// their rows once from GGUF into one allocation. There is still one V2
// output and one dependency edge per logical projection.
struct RowSet {
    const char *source;
    int rows;
    const char *role;
    int target=-1;
};
inline std::vector<int> stacked_projection(Program &p,const Registry &db,RowTeam &team,int &segment,int device,int cc,int h,
        FileBank &file,int source,int gamma,int input,Storage &weights,Storage &out,const char *name,std::initializer_list<RowSet> sets){
    int rows=0;
    for(const auto &item:sets){
        require(item.rows>0 && item.rows<=INT_MAX/h-rows,"stacked projection dimensions");
        rows+=item.rows;
    }
    const bool distributed=team.split(device,h,rows,db);
    weights.reserve(device,size_t(distributed?team.here:rows)*h*sizeof(half));
    if(!out.p)out.reserve(device,4ull*rows);
    require(out.d==device && out.bytes==4ull*rows,"stacked projection output size");
    const int matrix=p.buffer(device,weights.bytes,weights.p,Dynamic::None,name,true);
    std::vector<int> ids;
    size_t row=0;
    for(const auto &item:sets){
        const size_t count=size_t(item.rows)*h;
        const auto half_rows=file.read_tensor<half>(item.source,Scalar::F16,count);
        if(distributed)team.upload(weights,half_rows.data(),int(row),item.rows);
        else weights.put(half_rows.data(),count*sizeof(half),row*h*sizeof(half));
        auto *view=out.get<float>(4*row);
        int id=item.target;
        if(id<0)id=p.buffer(device,4ull*item.rows,view,Dynamic::Token,item.role);
        else{
            const auto &slot=p.buffers.at(id);
            require(slot.address==view && slot.device==device && slot.bytes==4ull*item.rows,
                    "stacked value alias mismatch");
        }
        ids.push_back(id);
        row+=item.rows;
    }
    Key key;key.op=Op::Gemv;key.cc=cc;key.columns=key.ld=h;key.rows=rows;key.weights=Scalar::F16;key.align=16;
    Key norm=key;norm.op=Op::Norm;norm.weights=Scalar::F32;norm.rows=1;
    if(!distributed || !team.prepost)p.add(segment,norm,db.bind(norm),{source,gamma},{input});
    if(distributed)team.describe(p,db,segment,key,device,matrix,input,out,ids,norm,source,gamma);
    else p.add(segment,key,db.bind(key),{matrix,input},ids);
    return ids;
}
}} // namespace p60::text
