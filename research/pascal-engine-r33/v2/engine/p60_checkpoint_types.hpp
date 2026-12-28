#pragma once
#include <cstddef>
namespace p60 {
struct ValidationRange {
    int first,limit,capacity;
    int size()const{return limit-first;}
};
struct StateUsage {
    int positions=0,capacity=0;
    std::size_t kv_reserved=0,kv_live=0,recurrent=0,checkpoint=0;
};
}
