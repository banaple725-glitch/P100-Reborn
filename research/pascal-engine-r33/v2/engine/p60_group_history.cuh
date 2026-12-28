#pragma once
namespace p60 { namespace attention {
// K and V share an indexing rule. The group number in the model remains
// absolute for Q, sinks and output projections. Only the physical index into
// storage changes. Zero local groups denotes one contiguous table.
struct GroupHistory {
    int first=0,count=0;
    struct Slot {int index;bool local;};
    __host__ __device__ Slot at(int group)const{
        if(group<first)return {group,false};
        if(group<first+count)return {group-first,true};
        return {group-count,false};
    }
};
}} // p60::attention

