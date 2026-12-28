#pragma once
#include "p60_runtime.cuh"
#include <sstream>
#include <fstream>
#include <iomanip>
#include <sched.h>
namespace p60 {namespace placement {
// Cache the result of device search, never raw pointers, weights, or live
// CUDA objects. A hit must be lowered and fitted with current free memory.
// The front end supplies a model, operator, request and executable stamp.
inline std::string placement_file(const std::vector<Device> &pool,const char *setting){
    const auto *prefix=std::getenv(setting);
    if(!prefix || !*prefix)return {};
    std::ostringstream info;
    int driver=0;check(cudaDriverGetVersion(&driver));
    info<<driver;
    cpu_set_t cores;
    CPU_ZERO(&cores);
    if(sched_getaffinity(0,sizeof(cores),&cores)!=0)return {};
    for(int cpu=0;cpu<CPU_SETSIZE;++cpu)if(CPU_ISSET(cpu,&cores))info<<','<<cpu;
    for(const auto &d:pool){
        cudaDeviceProp prop;check(cudaGetDeviceProperties(&prop,d.id));
        info<<'/'<<d.id<<'/'<<d.cc<<'/'<<prop.multiProcessorCount<<'/'<<d.total<<'/'<<d.root<<'/'<<d.numa
            <<'/'<<prop.pciDomainID<<'/'<<prop.pciBusID<<'/'<<prop.pciDeviceID<<'/'<<d.bytes_us<<'/'<<d.fp32_ops_us
            <<'/'<<d.link_bytes_us<<'/'<<d.root_bytes_us;
        info.write(prop.uuid.bytes,sizeof(prop.uuid.bytes));
    }
    uint64_t key=14695981039346656037ull;
    for(unsigned char c:info.str())key=(key^c)*1099511628211ull;
    return std::string(prefix)+"-"+std::to_string(key)+".tsv";
}
inline void receipt(const char *role,bool hit){
    if(const char *log=std::getenv("P60_PLACEMENT_RECEIPT")){
        std::ofstream f(log,std::ios::app);
        f<<role<<' '<<int(hit)<<'\n';
        require(bool(f),"writing placement metadata");
    }
}
inline void save_cached(const std::string &file,const std::string &data){
    if(file.empty())return;
    std::string temp=file+"."+std::to_string(getpid());
    std::ofstream f(temp,std::ios::binary);
    f<<data;f.close();
    require(bool(f) && std::rename(temp.c_str(),file.c_str())==0,"writing persistent placement");
}
struct PlacementCache {
    std::string file;
    std::vector<int> selected;
    int front=0;
    void open(const std::vector<Device> &cards,int low,int high){
        file=placement_file(cards,"P60_PLAN_FILE");
        if(file.empty())return;
        std::ifstream f(file);
        if(!f)return;
        std::string label;int width;
        if(!(f>>label>>front>>width) || label!="p60-placement-v1" || width<low || width>high ||
           width>int(cards.size()) || front<0 || front>width)return;
        std::vector<int> order;
        for(int j=0;j<width;++j){
            int index=-1;
            if(!(f>>index) || index<0 || index>=int(cards.size()) ||
               std::find(order.begin(),order.end(),index)!=order.end())return;
            order.push_back(index);
        }
        selected=std::move(order);
    }
    bool active()const{return !selected.empty();}
    void save(const std::vector<Device> &pool,const std::vector<Device> &ordered,int attention=0)const{
        if(file.empty())return;
        receipt("placement",active());
        if(active())return;
        std::ostringstream text;
        text<<"p60-placement-v1 "<<attention<<' '<<ordered.size();
        for(auto &d:ordered){
            auto at=std::find_if(pool.begin(),pool.end(),[&](const auto &v){return v.id==d.id;});
            require(at!=pool.end(),"placed device outside pool");
            text<<' '<<int(at-pool.begin());
        }
        save_cached(file,text.str()+"\n");
    }
};
}} // namespace p60::placement
