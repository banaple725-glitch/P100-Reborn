#pragma once
#include "p60_runtime.cuh"
namespace p60 {
struct ResidentKV {
    CacheLayout layout;
    Storage backing;
    Buffer keys,values,index;
    void reserve(int d,CacheLayout shape){
        require(d>=0,"KV history requires a device");
        layout=shape;
        backing.reserve(d,layout.bytes());
        const size_t k=layout.key_row()*layout.slots(),v=layout.value_row()*layout.slots();
        keys=backing.view(0,k);
        values=backing.view(k,v);
        if(layout.index_bytes)index=backing.view(k+v,backing.bytes-k-v);
    }
    int bind(Program &program,const Buffer &plane,const char *name)const{
        return program.buffer(plane.d,plane.bytes,plane.p,Dynamic::History,name,true);
    }
};
} // p60
