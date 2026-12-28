#pragma once
#include "p60_scan_table.hpp"
#include <algorithm>
#include <vector>

namespace p60 { namespace backend {
// Keep the original read-only CPU text input mapping. A long first pass
// may displace earlier pages while model weights and KV are still being
// filled. Resolve only observed holes, in address order, once per binding.
struct TableResidency {
    size_t pages=0,missing=0,runs=0,remaining=0;
    uint64_t elapsed_us=0;
    int error=0;
    void finish(const void *data,size_t length){
        using Clock=std::chrono::steady_clock;
        auto begin=Clock::now();
        const long block=sysconf(_SC_PAGESIZE);
        if(!data || !length || block<=0){error=EINVAL;return;}
        const size_t page=size_t(block),slop=uintptr_t(data)%page;
        if(length>SIZE_MAX-slop){error=EOVERFLOW;return;}
        auto *start=reinterpret_cast<char *>(uintptr_t(data)-slop);
        const size_t extent=slop+length;
        pages=1+(extent-1)/page;
        std::vector<unsigned char> status(pages);
        if(mincore(start,extent,status.data())){error=errno;return;}
        for(size_t j=0;j<pages;){
            if(status[j]&1){++j;continue;}
            const size_t first=j;
            do ++j;while(j<pages && !(status[j]&1));
            ++runs;missing+=j-first;
            for(size_t i=first;i<j;++i)
                (void)*reinterpret_cast<const volatile unsigned char *>(start+(i?i*page:slop));
        }
        if(missing){
            if(mincore(start,extent,status.data())){error=errno;return;}
            for(auto v:status)remaining+=!(v&1);
        }
        if(madvise(start,extent,MADV_RANDOM))error=errno;
        elapsed_us=std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-begin).count();
    }
};
}} // p60::backend
