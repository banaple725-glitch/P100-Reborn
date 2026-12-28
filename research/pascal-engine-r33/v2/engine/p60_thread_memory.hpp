#pragma once
#include <linux/mempolicy.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <cerrno>
namespace p60 {namespace backend {
// Opt in only for a calling CPU thread whose existing policy is default.
// No migration, affinity change, global knob or strict allocation binding.
// Linux descendants inherit this preference while it is in force.
class ThreadMemory {
    bool own=false;
public:
    unsigned node=0;
    int before=-1,error=0;
    explicit ThreadMemory(bool enabled){
        if(!enabled)return;
        if(syscall(SYS_get_mempolicy,&before,nullptr,0ul,nullptr,0ul)){
            error=errno;return;
        }
        if(before!=MPOL_DEFAULT)return;
        unsigned cpu;
        if(syscall(SYS_getcpu,&cpu,&node,nullptr)){error=errno;return;}
        if(node>=sizeof(unsigned long)*8){error=ERANGE;return;}
        unsigned long bit=1ul<<node;
        if(syscall(SYS_set_mempolicy,MPOL_PREFERRED,&bit,8ul*sizeof(bit))){
            error=errno;return;
        }
        own=true;
    }
    ThreadMemory(const ThreadMemory &)=delete;
    ThreadMemory &operator=(const ThreadMemory &)=delete;
    bool active()const{return own;}
    ~ThreadMemory(){
        if(own)syscall(SYS_set_mempolicy,MPOL_DEFAULT,nullptr,0ul);
    }
};
}} // namespace p60::backend
