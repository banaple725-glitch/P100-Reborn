#pragma once
// Optional Linux CPU policy for a dedicated inference process only.
// Existing pages are NEVER moved, pinned, unmapped or prefetched here.
// Restrict the policy to the process's own private, anonymous CPU maps.
#include <sys/syscall.h>
#include <unistd.h>
#include <linux/mempolicy.h>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <cerrno>
#include <vector>
namespace p60 {namespace backend {
struct LocalPages {
    unsigned node=0,accepted=0,failed=0;
    size_t bytes=0;
    int error=0;
    void prefer_current_node(){
        unsigned core=0;
        if(syscall(SYS_getcpu,&core,&node,nullptr)!=0 || node>=8*sizeof(unsigned long)){
            error=EINVAL;return;
        }
        FILE *file=std::fopen("/proc/self/maps","r");
        if(!file){error=errno;return;}
        struct Region {unsigned long address,length;};
        std::vector<Region> ranges;
        char line[4096];
        while(std::fgets(line,sizeof(line),file)){
            unsigned long a=0,b=0,offset=0,ino=0;
            char perm[8]={},dev[16]={},label[64]={};
            int fields=std::sscanf(line,"%lx-%lx %7s %lx %15s %lu %63s",&a,&b,perm,&offset,dev,&ino,label);
            if(fields<6 || (fields==7 && std::strcmp(label,"[heap]") && std::strcmp(label,"[stack]")))continue;
            if(ino || offset || std::strcmp(perm,"rw-p") || std::strcmp(dev,"00:00") || b<=a)continue;
            ranges.push_back({a,b-a});
        }
        std::fclose(file);
        unsigned long mask=1ul<<node;
        for(auto r:ranges){
            long rc=syscall(SYS_mbind,reinterpret_cast<void*>(r.address),r.length,MPOL_PREFERRED,&mask,
                            unsigned(sizeof(mask)*8),0ul);
            if(rc){++failed;error=errno;}else{++accepted;bytes+=r.length;}
        }
    }
};
}}

