#pragma once
#include <vector>
#include "p60_sector_rows.cuh"
namespace p60 { namespace fast {
// An acceleration structure; the canonical indexer keys, positions,
// masking and GDN state remain wholly owned by the original cache.
struct SectorCache {
    struct Plane {
        const void *source=nullptr;
        cudaStream_t stream=nullptr;
        uint2 *packed=nullptr;
        unsigned capacity=0,rows=0,pitch=0,first=0;
        uint64_t serial=0;
    };
    std::vector<Plane> layers;
    void release(int d){
        if(layers.empty())return;
        int current;CUDA_CHECK(cudaGetDevice(&current));
        CUDA_CHECK(cudaSetDevice(d));
        for(auto &p:layers)if(p.packed)CUDA_CHECK(cudaFree(p.packed));
        layers.clear();CUDA_CHECK(cudaSetDevice(current));
    }
    Plane &bind(const void *src,cudaStream_t stream,unsigned count){
        Plane *at=nullptr;
        for(auto &p:layers)if(p.source==src && p.stream==stream){at=&p;break;}
        if(!at){
            layers.emplace_back();
            at=&layers.back();at->source=src;at->stream=stream;
        }
        if(count>at->capacity){
            if(at->packed)CUDA_CHECK(cudaFree(at->packed));
            at->rows=0;at->capacity=(count+1023u)&~1023u;
            CUDA_CHECK(cudaMalloc(&at->packed,size_t(at->capacity)*256));
        }
        return *at;
    }
};
SectorCache &sector_cache(ggml_backend_cuda_context &);
}}
