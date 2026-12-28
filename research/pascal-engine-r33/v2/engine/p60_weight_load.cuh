#pragma once
#include "p60_runtime.cuh"
#include "p60_weight_rows.hpp"
#include "p60_mxfp4.cuh"
namespace p60 { namespace weights {
template<class Out> static __global__ void convert_bf16(const unsigned short *src,Out *dst,int n,unsigned long long *bad){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n){
        float x=__uint_as_float(unsigned(src[i])<<16);
        if constexpr(std::is_same_v<Out,half>){
            half h=__float2half_rn(x);
            dst[i]=h;
            if(!isfinite(__half2float(h)))atomicAdd(bad,1ull);
            else if(__half2float(h)!=x)atomicAdd(bad+1,1ull);
        }else{
            dst[i]=x;
            if(!isfinite(x))atomicAdd(bad,1ull);
        }
    }
}
// Only the loader owns a CPU view of parameters. Each destination is a
// final card-local allocation. The catalog is closed before the first token.
struct Uploader {
    Storage staging,status,table;
    uint64_t total=0,other=0;
    std::vector<unsigned char> pack;
    static constexpr uint64_t temporary_bytes=(32ull<<20)+4096*4+sizeof(Counts);
    explicit Uploader(int device){
        staging.reserve(device,32u<<20);
        const auto &entries=format_table();
        table.reserve(device,sizeof(entries));table.put(entries.data(),table.bytes);
        status.reserve(device,sizeof(Counts));
        check(cudaMemset(status.p,0,status.bytes));
    }
    Counts finish(){
        Counts counts{};check(cudaSetDevice(staging.d));
        check(cudaMemcpy(counts.data(),status.p,status.bytes,cudaMemcpyDeviceToHost));
        if(counts[0] || counts[2]+counts[3]+counts[4]+counts[5])
            throw std::runtime_error("nonfinite BF16/FP16="+std::to_string(counts[0])+
                " MX rounded="+std::to_string(counts[2])+" underflow="+std::to_string(counts[3])+
                " overflow="+std::to_string(counts[4])+" invalidScale="+std::to_string(counts[5]));
        return counts;
    }
    const void *gather(const unsigned char *src,int row,int count,size_t pitch,size_t width){
        src+=size_t(row)*pitch;
        if(pitch==width)return src;
        pack.resize(size_t(count)*width);
        for(int j=0;j<count;++j)std::memcpy(pack.data()+size_t(j)*width,src+size_t(j)*pitch,width);
        return pack.data();
    }
    template<class T>
    void bf(T *dst,const unsigned char *src,int rows,int stride,int width,int first=0){
        require(rows>0 && first>=0 && width>0 && first+width<=stride,"BF16 slice");
        if constexpr(std::is_same_v<T,half>)other+=uint64_t(rows)*width;
        const int step=int(staging.bytes/(width*2ull));
        require(step>0,"BF16 loader row too wide");
        for(int i=0;i<rows;i+=step){
            int n=std::min(step,rows-i),size=n*width;
            staging.put(gather(src+first*2,i,n,stride*2,width*2),size_t(size)*2);
            convert_bf16<T><<<(size+255)/256,256>>>(staging.get<unsigned short>(),dst+size_t(i)*width,size,status.get<unsigned long long>());
            check(cudaGetLastError());
        }
    }
    void expand(half *dst,const unsigned char *codes,const unsigned char *scales,const Rows &slice){
        require(slice.offset%32==0 && !(slice.pitch%32 || slice.begin%32 || slice.width%32) &&
                !(reinterpret_cast<uintptr_t>(dst)&15),"MXFP4 row alignment");
        mx(dst,codes+slice.offset/2,scales+slice.offset/32,slice.count,slice.pitch/32,slice.begin/32,slice.width/32);
    }
private:
    // blockPitch and blockCount describe groups of 32 values. Row slices
    // can partition whole experts, paired MLP rows, or the down input axis.
    void mx(half *dst,const unsigned char *block,const unsigned char *scale,int rows,
            int blockPitch,int firstBlock,int blockCount){
        require(blockCount>0 && rows>0 && firstBlock>=0 && firstBlock+blockCount<=blockPitch,"MXFP4 slice");
        total+=uint64_t(rows)*blockCount*32;
        const int step=int(staging.bytes/(17ull*blockCount));
        require(step>0,"MXFP4 loader row too wide");
        for(int i=0;i<rows;i+=step){
            int n=std::min(step,rows-i),groups=n*blockCount,pairs=groups*16;
            staging.put(gather(block+16*firstBlock,i,n,16*blockPitch,16*blockCount),pairs);
            staging.put(gather(scale+firstBlock,i,n,blockPitch,blockCount),groups,pairs);
            const int words=pairs/4;
            expand_e2m1<<<(words+255)/256,256>>>(staging.get<unsigned>(),staging.get<unsigned char>(pairs),
                reinterpret_cast<uint4*>(dst)+size_t(i)*blockCount*4,words,table.get<unsigned>(),status.get<unsigned long long>());
            check(cudaGetLastError());
        }
    }
};
}} // p60::weights

