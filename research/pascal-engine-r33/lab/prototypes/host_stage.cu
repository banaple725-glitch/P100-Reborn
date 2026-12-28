// SPDX-License-Identifier: MIT
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
static void ck(cudaError_t e){if(e!=cudaSuccess){fprintf(stderr,"%s\n",cudaGetErrorString(e));std::exit(2);}}
int main(int argc,char**argv){
    const int a=argc>1?atoi(argv[1]):0,b=argc>2?atoi(argv[2]):1;
    const size_t n=argc>3?strtoull(argv[3],nullptr,10):8192;
    const int it=argc>4?atoi(argv[4]):1000;
    int count;ck(cudaGetDeviceCount(&count));
    if(a<0||b<0||a==b||a>=count||b>=count||n==0||n>(1u<<26)||it<1||it>1000000)return 3;
    unsigned char *h,*da,*db;
    cudaStream_t sa,sb;cudaEvent_t ready,done;
    ck(cudaSetDevice(a));ck(cudaHostAlloc(&h,n,cudaHostAllocPortable));ck(cudaMalloc(&da,n));
    ck(cudaStreamCreateWithFlags(&sa,cudaStreamNonBlocking));ck(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
    ck(cudaMemsetAsync(da,0x5a,n,sa));ck(cudaStreamSynchronize(sa));
    ck(cudaSetDevice(b));ck(cudaMalloc(&db,n));ck(cudaStreamCreateWithFlags(&sb,cudaStreamNonBlocking));
    ck(cudaEventCreateWithFlags(&done,cudaEventDisableTiming));
    for(int method=0;method<2;++method){
        std::vector<double> us;us.reserve(it);
        for(int i=-10;i<it;++i){
            const auto t=std::chrono::steady_clock::now();
            ck(cudaSetDevice(a));ck(cudaMemcpyAsync(h,da,n,cudaMemcpyDeviceToHost,sa));
            if(method==0)ck(cudaStreamSynchronize(sa));else ck(cudaEventRecord(ready,sa));
            ck(cudaSetDevice(b));if(method==1)ck(cudaStreamWaitEvent(sb,ready,0));
            ck(cudaMemcpyAsync(db,h,n,cudaMemcpyHostToDevice,sb));
            ck(cudaEventRecord(done,sb));ck(cudaEventSynchronize(done));
            if(i>=0)us.push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t).count());
        }
        std::vector<unsigned char> read(n);ck(cudaMemcpy(read.data(),db,n,cudaMemcpyDeviceToHost));
        if(std::any_of(read.begin(),read.end(),[](unsigned char c){return c!=0x5a;}))return 4;
        std::sort(us.begin(),us.end());
        printf("src=%d dst=%d bytes=%zu method=%s p50_us=%.3f p95_us=%.3f\n",a,b,n,method?"event":"host_sync",us[us.size()/2],us[(us.size()-1)*95/100]);
    }
    ck(cudaSetDevice(b));ck(cudaEventDestroy(done));ck(cudaStreamDestroy(sb));ck(cudaFree(db));
    ck(cudaSetDevice(a));ck(cudaEventDestroy(ready));ck(cudaStreamDestroy(sa));ck(cudaFree(da));ck(cudaFreeHost(h));
}
