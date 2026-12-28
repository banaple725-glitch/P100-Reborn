#pragma once
#include "p60_scan_table.hpp"
#include "p60_thread_memory.hpp"
#include <future>
#include <ostream>
namespace p60 { namespace backend {
// Lifetime belongs to a single input binding. Only the read-only mapping
// and its extent cross the thread boundary. No token, logits or state can
// be consumed ahead of time. Destruction also joins an outstanding task.
class TableTask {
    using Clock=std::chrono::steady_clock;
    std::future<ScanTable> pending;
    bool overlapped=false;
public:
    void prepare(const void *rows,size_t bytes,bool overlap,bool local){
        if(!rows || !bytes)return;
        overlapped=overlap;
        pending=std::async(overlap?std::launch::async:std::launch::deferred,[=](){
            ThreadMemory memory(local);
            ScanTable result;
            result.prepare(rows,bytes,true);
            return result;
        });
        if(!overlap)pending.wait();
    }
    void finish(std::ostream &plan){
        if(!pending.valid())return;
        auto start=Clock::now();
        const auto scan=pending.get();
        const auto stall=std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-start).count();
        if(scan.error)throw std::runtime_error("read-only input table mapping policy");
        plan<<"table_scan bytes="<<scan.bytes<<" us="<<scan.elapsed_us
            <<" major="<<scan.major<<" minor="<<scan.minor<<"\n";
        plan<<"table_prepare overlap="<<overlapped<<" wait_us="<<(overlapped?stall:scan.elapsed_us)<<"\n";
    }
};
}} // p60::backend
