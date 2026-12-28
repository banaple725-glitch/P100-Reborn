#pragma once
#include "p60_issue_assist.hpp"
#include <cstddef>
#include <cstdint>
namespace p60 { namespace backend {
// Start CPU reads for a concrete, already authorized set of embedding
// indices. One prefetch hint alone cannot start a missing-page read on
// x86. Keep the original copy, FP16 conversion and alias handling intact.
template<unsigned Width>
class RowFetch {
    static_assert(Width>1 && Width<=8);
    IssueAssist work[Width-1];
public:
    void request(const void *base,const int32_t *rows,int n,size_t stride){
        auto part=[&](int p){
            for(int i=p;i<n;i+=Width){
                const auto *address=static_cast<const unsigned char*>(base)+size_t(rows[i])*stride;
                (void)*static_cast<const volatile unsigned char *>(address);
                for(size_t off=0;off<stride;off+=64)__builtin_prefetch(address+off,0,2);
            }
        };
        struct Call {
            decltype(part) *fn;
            int index;
            void operator()(){(*fn)(index);}
        } tasks[Width-1];
        for(unsigned j=0;j<Width-1;++j){
            tasks[j]={&part,int(j+1)};
            work[j].start(tasks[j]);
        }
        part(0);
        for(auto &worker:work)worker.join();
    }
};
}}
