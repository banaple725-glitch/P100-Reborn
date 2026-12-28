#pragma once
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>

namespace p60 {
// A read-only view of one bounded file span. Pointers into the span
// remain valid for the lifetime of this object. No staging or residency
// decisions are made here.
class MappedFile {
    void *mapping;
    size_t mapped,skip;
public:
    explicit MappedFile(const std::string &path,size_t origin=0,size_t extent=0){
        const long page=sysconf(_SC_PAGESIZE);
        if(page<=0)throw std::runtime_error("invalid mapping alignment");
        const int fd=open(path.c_str(),O_RDONLY|O_CLOEXEC);
        if(fd<0)throw std::runtime_error("open tensor file "+path);
        struct stat info{};
        if(fstat(fd,&info)!=0 || info.st_size<=0 || uint64_t(info.st_size)>SIZE_MAX ||
           origin>=size_t(info.st_size) || extent>size_t(info.st_size)-origin){
            close(fd);throw std::runtime_error("file extent");
        }
        if(!extent)extent=size_t(info.st_size)-origin;
        skip=origin%size_t(page);
        mapped=extent+skip;
        mapping=mmap(nullptr,mapped,PROT_READ,MAP_PRIVATE,fd,off_t(origin-skip));
        close(fd);
        if(mapping==MAP_FAILED)throw std::runtime_error("map tensor span");
    }
    MappedFile(const MappedFile&)=delete;
    MappedFile &operator=(const MappedFile&)=delete;
    ~MappedFile(){munmap(mapping,mapped);}
    void random_access()const{
        if(madvise(mapping,mapped,MADV_RANDOM))throw std::runtime_error("tensor access advice");
    }
    const unsigned char *view(size_t offset,size_t bytes)const{
        if(!bytes || offset>mapped-skip || bytes>mapped-skip-offset)
            throw std::runtime_error("tensor range");
        return static_cast<const unsigned char*>(mapping)+skip+offset;
    }
};
}

