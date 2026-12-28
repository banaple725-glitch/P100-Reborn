#pragma once
#include "p60_feed.hpp"
namespace p60 { namespace weights {
// Logical elements, independent of the file format. A column slice of
// the down projection must keep its original source stride.
struct Rows {
    uint64_t offset;
    int count,pitch,begin,width;
    uint64_t elements()const{return uint64_t(count)*width;}
    uint64_t bytes()const{return 2*elements();}
    bool contiguous()const{return !begin && width==pitch;}
};
class ExpertSlice {
    const int hidden,inner,banks,first,amount,start,width;
    const std::vector<int> *order;
    int physical(int slot)const{
        require(slot>=0 && slot<amount,"local bank index");
        const int index=order?order->at(first+slot):first+slot;
        require(index>=0 && index<banks,"expert source row");
        return index;
    }
public:
    ExpertSlice(const FeedSpec &feed,int e0,int n,int c0,int extent,
                const std::vector<int> *logical=nullptr)
        :hidden(feed.matrix.hidden),inner(feed.matrix.intermediate),banks(feed.experts()),
         first(e0),amount(n),start(c0),width(extent),order(logical){
        require(feed.routed() && first>=0 && n>0 && first<=banks-n &&
                start>=0 && width>0 && start<=inner-width && width<=INT_MAX/2 &&
                amount<=INT_MAX/hidden,"expert row placement");
        if(feed.encoding==WeightEncoding::MXFP4)
            require((hidden|inner|start|width)%32==0,"MXFP4 projection group boundary");
    }
    // One row per channel in a separate gate/up matrix, two rows per
    // channel if interleaved. Concatenated planes are whole-expert only.
    Rows up(int slot,bool pair=false,bool planar=false)const{
        require(!planar || (pair && !start && width==inner),"partial planar pair");
        const int stride=pair?2:1;
        return {(uint64_t(physical(slot))*inner+start)*stride*hidden,
                stride*width,hidden,0,hidden};
    }
    Rows down(int slot=0,bool together=false)const{
        require(!together || (!order && !slot),"unordered down slices");
        return {uint64_t(physical(slot))*hidden*inner,(together?amount:1)*hidden,inner,start,width};
    }
    uint64_t resident()const{return 6ull*hidden*amount*width;}
};
}}
