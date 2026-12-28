#pragma once
#include <cerrno>
#include <unistd.h>
#include <sys/mman.h>
#include <cstdint>
#include <cstddef>
namespace p60 {namespace backend {
// Populate page tables for an already mapped read-only CPU input table.
// The file and its cached pages remain unmanaged and reclaimable.
inline int populate_input(const void *data,size_t bytes){
#if defined(MADV_POPULATE_READ)
    const long page=sysconf(_SC_PAGESIZE);
    if(page<=0 || !data || !bytes)return EINVAL;
    const auto first=reinterpret_cast<uintptr_t>(data);
    const size_t slop=first%size_t(page);
    if(bytes>SIZE_MAX-slop)return EOVERFLOW;
    if(madvise(reinterpret_cast<void*>(first-slop),bytes+slop,MADV_POPULATE_READ)!=0)return errno;
    return 0;
#else
    return ENOTSUP;
#endif
}
}}

