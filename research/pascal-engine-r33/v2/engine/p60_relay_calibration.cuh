#pragma once
#include "p60_host_paths.cuh"
#include <algorithm>
#include <array>
#include <iomanip>

namespace p60 { namespace placement { namespace relay {
// Measure the control and data path of a ranked-view request without
// creating an expert, evaluating a model row, or issuing a peer transfer.
// The two host pages stay disjoint until the receiver has finished.
template<bool Read> static __global__ void mapped_words(unsigned *dst,const unsigned *src,int count){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count)dst[i]=Read?__ldcv(src+i):src[i];
}
struct Point {
    Lane lane;
    Storage local;
    unsigned *page=nullptr;
    explicit Point(int device,size_t bytes,void *reply):lane(device){
        local.reserve(device,bytes);
        check(cudaHostGetDevicePointer(&page,reply,0));
        check(cudaMemsetAsync(local.p,0,bytes,lane.stream));
        check(cudaStreamSynchronize(lane.stream));
    }
};
struct Stamp {
    cudaEvent_t event=nullptr;
    Stamp(){check(cudaEventCreate(&event));}
    Stamp(const Stamp&)=delete;
    ~Stamp(){cudaEventDestroy(event);}
};
inline Transfer measure(Point &from,Point &to,Storage &input,int width,size_t header){
    // Each sample is a full round trip. Both timestamps use the same
    // owner stream, even if the host has several independent PCI roots.
    auto &a=from.lane;
    auto &b=to.lane;
    a.select();
    constexpr int samples=11;
    std::array<Stamp,samples+1> marks;
    auto duration=[&](int n){
        const size_t bytes=sizeof(unsigned)*size_t(n)+header;
        auto send=[&](){
            check(cudaMemcpyAsync(input.p,from.local.p,bytes,cudaMemcpyDeviceToHost,a.stream));
            a.publish();
            b.select();b.wait(a);
            check(cudaMemcpyAsync(to.local.p,input.p,bytes,cudaMemcpyHostToDevice,b.stream));
            mapped_words<false><<<div_up(n,128),128,0,b.stream>>>(to.page,to.local.get<unsigned>(header),n);
            check(cudaPeekAtLastError());
            b.publish();
            a.select();a.wait(b);
            mapped_words<true><<<div_up(n,128),128,0,a.stream>>>(from.local.get<unsigned>(header),from.page,n);
            check(cudaPeekAtLastError());
        };
        send(); // Establish this direction before the first timed call.
        check(cudaEventRecord(marks[0].event,a.stream));
        for(int i=0;i<samples;++i){
            send();
            check(cudaEventRecord(marks[i+1].event,a.stream));
        }
        check(cudaEventSynchronize(marks.back().event));
        std::array<double,samples> t;
        for(int i=0;i<samples;++i){
            float ms;
            check(cudaEventElapsedTime(&ms,marks[i].event,marks[i+1].event));
            t[i]=ms*1000.;
        }
        std::sort(t.begin(),t.end());
        require(t.front()>0 && std::isfinite(t.back()),"invalid relay time");
        return std::make_pair(t[samples/2],t[9]);
    };
    const auto small=duration(width);
    const auto large=duration(width*16);
    const size_t reference=header+8ull*width;
    // A large-packet payload rate is always positive and includes the cost
    // of both event edges. Keep the measured small-message intercept.
    return {reference,small.first,small.second,(header+128.*width)/large.first};
}
} // relay
inline HostPaths relay_paths(const std::vector<Device> &cards,const LayerSpec &model){
    const char *prior=std::getenv("P60_RELAY_PROFILE");
    const char *out=std::getenv("P60_CALIBRATE_RELAY");
    if(prior || !out || cards.size()<2)return HostPaths(prior);
    const auto file=placement_file(cards,"P60_PATH_FILE");
    if(!file.empty()){
        std::ifstream saved(file);
        if(saved){
            std::ofstream target(out);
            target<<saved.rdbuf();target.close();
            require(bool(target),"restoring relay table");
            receipt("relay",true);
            return HostPaths(out);
        }
        receipt("relay",false);
    }
    const int h=model.hidden;
    require(h>0 && h<INT_MAX/32 && model.route.k>0,"relay dimensions");
    const size_t header=sizeof(Rank)*size_t(model.route.k);
    const size_t maximum=header+64ull*h;
    Storage input,reply;
    input.reserve(-1,maximum);
    reply.reserve(-1,maximum,true);
    std::vector<std::unique_ptr<relay::Point>> devices;
    for(const auto &d:cards)devices.emplace_back(std::make_unique<relay::Point>(d.id,maximum,reply.p));
    std::ostringstream rows;
    rows<<"p60-host-paths-v1\n"<<std::setprecision(10);
    for(auto &a:devices)for(auto &b:devices)if(a!=b){
        const auto t=relay::measure(*a,*b,input,h,header);
        rows<<bus_name(a->lane.device)<<" "<<bus_name(b->lane.device)<<" "
            <<t.bytes<<" "<<t.median<<" "<<t.p90<<" "<<t.bytes_us<<"\n";
    }
    std::ofstream table(out);
    table<<rows.str();table.close();
    require(bool(table),"writing directed relay profile");
    save_cached(file,rows.str());
    return HostPaths(out);
}
}} // p60::placement
