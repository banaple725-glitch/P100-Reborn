#pragma once
#include "p60_runtime.cuh"
#include <sys/stat.h>
namespace p60 {
// Local activation comparison only. Neither sampling nor file operations
// are part of the normal decoder graph. Match the existing operand format.
struct BoundaryTrace {
    std::string dest;
    size_t frames=0,rows=0;
    BoundaryTrace(const std::string &path,size_t limit):dest(path+"/boundaries"),frames(limit){
        require(frames && mkdir(dest.c_str(),0700)==0,"cannot create activation directory");
    }
    bool active(size_t position)const{return position<frames;}
    struct Slice {const char *key;const void *address;size_t bytes;bool host=false;};
    void save(const Lane &lane,int layer,size_t position,const char *edge,
              std::initializer_list<Slice> fields){
        lane.select();
        const auto path=dest+"/"+edge+"-"+std::to_string(layer)+"-"+std::to_string(position)+".dat";
        std::ofstream out(path,std::ios::binary);
        for(const auto &field:fields){
            std::vector<char> bytes(field.bytes);
            if(field.host){
                check(cudaStreamSynchronize(lane.stream));
                std::memcpy(bytes.data(),field.address,field.bytes);
            }else{
                check(cudaMemcpyAsync(bytes.data(),field.address,field.bytes,cudaMemcpyDeviceToHost,lane.stream));
                check(cudaStreamSynchronize(lane.stream));
            }
            out<<field.key<<" "<<field.bytes<<"\n";
            out.write(bytes.data(),field.bytes);
        }
        out.close();require(bool(out),"activation trace write");++rows;
    }
    void dump(std::ostream &out)const{out<<"boundary_trace diagnostic=1 frames="<<frames<<" rows="<<rows<<"\n";}
};
} // namespace p60
