#pragma once
#include "p60_read_pages.hpp"
#include <algorithm>
#include <vector>
namespace p60 { namespace backend {
// Small page-table setup for read-only embedding tables. Inspect the
// mapping of this process only. mincore is a momentary observation, not a
// pin or a guarantee that a later access cannot fault. No model contents
// or token indices are consulted.
struct ResidentInput {
    size_t pages=0,present=0,prepared=0,spans=0;
    int error=0;
    void attach(const void *data,size_t bytes){
        const long page=sysconf(_SC_PAGESIZE);
        if(!data || !bytes || page<=0){error=EINVAL;return;}
        uintptr_t start=reinterpret_cast<uintptr_t>(data);
        const size_t extra=start%size_t(page);
        if(bytes>SIZE_MAX-extra){error=EOVERFLOW;return;}
        auto *base=reinterpret_cast<char *>(start-extra);
        const size_t total=1+(bytes+extra-1)/page;
        pages+=total;
        const size_t step=1u<<16;
        std::vector<unsigned char> state(std::min(step,total));
        for(size_t i=0;i<total;i+=step){
            const size_t n=std::min(step,total-i);
            auto *part=base+i*page;
            if(mincore(part,n*page,state.data())){error=errno;return;}
            for(size_t j=0;j<n;){
                if(!(state[j]&1u)){++j;continue;}
                size_t first=j;
                do ++j;while(j<n && (state[j]&1u));
                present+=j-first;
                // Amortize the syscall. Isolated rows stay demand-paged.
                if(j-first<32)continue;
                int status=populate_input(part+first*page,(j-first)*page);
                if(status){error=status;return;}
                prepared+=j-first;++spans;
            }
        }
    }
};
}} // namespace p60::backend
