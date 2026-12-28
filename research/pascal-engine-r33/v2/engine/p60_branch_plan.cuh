#pragma once
#include "p60_arrival_order.hpp"
#include <cstdlib>
#include <cstring>
#include <vector>
#include <stdexcept>

namespace p60 { namespace placement {
// Only order independent siblings. Each ticket still carries the original
// physical slice number; reductions and pinned-page addresses use that number.
inline bool prioritize(const char *kind){
    const char *arg=std::getenv("P60_BRANCH_ORDER");
    return arg && (!std::strcmp(arg,"all") || !std::strcmp(arg,kind));
}
// The producer and join are never moved. Only the independent work in
// between is ordered. A graph containing both producer and local work
// is indivisible. Physical indexes continue to name the same return pages.
struct ForkOrder {
    bool last=false;
    explicit ForkOrder(const char *kind){
        const char *arg=std::getenv("P60_OWNER_LAST");
        last=arg && (!std::strcmp(arg,"all") || !std::strcmp(arg,kind));
    }
    template<class Owner,class Remote>
    void lower(int count,bool has_owner,bool issued,Owner local,Remote worker)const{
        if(!issued && has_owner && !last)local();
        for(int j=0;j<count;++j)worker(j);
        if(!issued && has_owner && last)local();
    }
};
struct Fanout {
    std::vector<int> order;
    int changed=0;
    template<class Cost>void bind(const char *kind,int size,int pinned,Cost cost){
        std::vector<BranchPrice> free;
        for(int j=0;j<size;++j){
            if(j<pinned)order.push_back(j);
            else free.push_back({j,cost(j)});
        }
        if(prioritize(kind))std::stable_sort(free.begin(),free.end(),
                    [](auto a,auto b){return a.cost>b.cost;});
        for(auto b:free){
            if(b.id!=int(order.size()))++changed;
            order.push_back(b.id);
        }
    }
    template<class Cost>void fork(const char *kind,int size,Cost price){
        // The first physical shard owns the input. Reorder the remote
        // siblings separately, then place its computation in the launch list.
        Fanout remote;
        remote.bind(kind,size-1,0,[&](int i){return price(i+1);});
        ForkOrder(kind).lower(size-1,true,false,[&]{order.push_back(0);},
            [&](int i){order.push_back(remote.order[i]+1);});
        for(int i=0;i<size;++i)changed+=order[i]!=i;
    }
    // Use the same branch order for a candidate price and its replay.
    // A single branch already includes the measured round trip. Charge
    // only the offsets of later launch packets, not a sum of branch times.
    template<class Cost>static double finish(const char *kind,int count,double interval,Cost price){
        Fanout issue;
        issue.fork(kind,count,price);
        double last=0,offset=0;
        for(int j:issue.order){
            last=std::max(last,offset+price(j));
            offset+=interval;
        }
        return last;
    }
    template<class T>void permute(std::vector<T> &items)const{
        if(!changed)return;
        auto old=items;
        for(size_t j=0;j<order.size();++j)items[j]=old.at(order[j]);
    }
};
}} // namespace p60::placement

