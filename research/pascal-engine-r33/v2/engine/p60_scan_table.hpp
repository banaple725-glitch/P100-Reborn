#pragma once
#include <cstddef>
#include <cstdint>
#include <chrono>
#include <sys/resource.h>
#include <sys/mman.h>
#include <unistd.h>
#include <cerrno>
namespace p60 { namespace backend {
// Read only an explicitly selected, bounded input table. Switch this
// mapping to normal file readahead for a single forward pass. No system
// VM settings, memory locks, duplicate weights or disk changes.
struct ScanTable {
    uint64_t bytes=0,elapsed_us=0;
    long major=0,minor=0;
    int error=0;
    void prepare(const void *data,size_t length,bool random){
        using Clock=std::chrono::steady_clock;
        const auto begin=Clock::now();
        const long page=sysconf(_SC_PAGESIZE);
        if(!data || !length || page<=0){error=EINVAL;return;}
        const uintptr_t ptr=reinterpret_cast<uintptr_t>(data);
        const size_t prefix=ptr%size_t(page);
        if(length>SIZE_MAX-prefix){error=EOVERFLOW;return;}
        void *start=reinterpret_cast<void *>(ptr-prefix);
        size_t span=prefix+length;
        if(madvise(start,span,MADV_NORMAL)){error=errno;return;}
        rusage a{},b{};
        getrusage(RUSAGE_THREAD,&a);
        const auto *base=static_cast<const volatile unsigned char *>(data);
        // Permit Linux's fault-around path to populate neighboring PTEs.
        (void)base[0];
        for(size_t i=size_t(page)-prefix;i<length;i+=size_t(page))(void)base[i];
        if(random && madvise(start,span,MADV_RANDOM))error=errno;
        getrusage(RUSAGE_THREAD,&b);
        major+=b.ru_majflt-a.ru_majflt;minor+=b.ru_minflt-a.ru_minflt;
        bytes+=length;
        elapsed_us+=std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-begin).count();
    }
};
}}
