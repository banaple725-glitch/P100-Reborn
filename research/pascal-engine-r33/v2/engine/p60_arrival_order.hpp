#pragma once
#include "p60_branch_price.hpp"
#include <cstdlib>
#include <stdexcept>
#include <vector>
namespace p60 { namespace placement {
// Each join consumes the same set of events in one stream with no
// intermediate work. The final writer for an event has already issued.
// Earlier releases can be retired before the slowest worker returns.
// Never permute a reduction, input buffer, expert or output slot.
struct ArrivalOrder {
    std::vector<int> order;
    unsigned moved=0;
    template<class Estimate>void bind(int n,double spacing,Estimate estimate,bool enabled=std::getenv("P60_ARRIVAL_ORDER")!=nullptr){
        if(n<2 || !enabled)return;
        std::vector<BranchPrice> eta;
        for(int j=0;j<n;++j)eta.push_back({j,estimate(j)+j*spacing});
        std::stable_sort(eta.begin(),eta.end(),[](auto a,auto b){return a.cost<b.cost;});
        for(auto v:eta){
            moved+=int(order.size())!=v.id;
            order.push_back(v.id);
        }
    }
    template<class T>void gather(std::vector<T> &waits)const{
        if(!moved)return;
        if(waits.size()!=order.size())throw std::logic_error("invalid event set");
        auto src=waits;
        for(size_t j=0;j<order.size();++j)waits[j]=src[order[j]];
    }
};
}} // p60::placement
