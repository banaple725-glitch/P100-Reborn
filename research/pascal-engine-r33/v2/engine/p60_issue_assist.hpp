#pragma once
#include <atomic>
#include <condition_variable>
#include <chrono>
#include <mutex>
#include <thread>
#include <exception>
#include <stdexcept>
namespace p60 { namespace backend {
// Only submit independent, prebound sibling streams. The caller publishes
// their producer before start(), and issues no wait on a worker event until
// join() has observed that worker's record API. No GPU synchronization here.
class IssueAssist {
    enum State { Idle,Pending,Stop };
    std::mutex lock;
    std::condition_variable wake;
    std::atomic<State> status{Idle};
    void *job=nullptr;
    void (*invoke)(void*)=nullptr;
    std::exception_ptr failure;
    std::thread loop;
    static void pause(){
#if defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#else
        std::this_thread::yield();
#endif
    }
    void serve(){
        for(;;){
            if(status.load(std::memory_order_acquire)==Idle){
                std::unique_lock<std::mutex> guard(lock);
                wake.wait(guard,[&]{return status.load(std::memory_order_acquire)!=Idle;});
            }
            if(status.load(std::memory_order_acquire)==Stop)return;
            try{invoke(job);}catch(...){failure=std::current_exception();}
            status.store(Idle,std::memory_order_release);
            // Consecutive layers normally issue a new batch within a few
            // hundred microseconds. Park across loading and request gaps.
            const auto until=std::chrono::steady_clock::now()+std::chrono::microseconds(440);
            do{
                for(int i=0;i<128 && status.load(std::memory_order_acquire)==Idle;++i)pause();
            }while(status.load(std::memory_order_acquire)==Idle && std::chrono::steady_clock::now()<until);
        }
    }
public:
    IssueAssist():loop([this]{serve();}){}
    IssueAssist(const IssueAssist&)=delete;
    ~IssueAssist(){
        while(status.load(std::memory_order_acquire)==Pending)std::this_thread::yield();
        {std::lock_guard<std::mutex> guard(lock);status.store(Stop,std::memory_order_release);}
        wake.notify_one();loop.join();
    }
    template<class F>void start(F &work){
        {
            std::lock_guard<std::mutex> guard(lock);
            if(status.load(std::memory_order_acquire)!=Idle)throw std::logic_error("parallel issue already active");
            job=&work;invoke=[](void *ptr){(*static_cast<F*>(ptr))();};
            status.store(Pending,std::memory_order_release);
        }
        wake.notify_one();
    }
    void join(){
        while(status.load(std::memory_order_acquire)==Pending)pause();
        if(failure){
            auto ex=failure;failure=nullptr;
            std::rethrow_exception(ex);
        }
    }
    template<class Other,class Local>void split(Other other,Local here){
        start(other);
        try{here();}catch(...){join();throw;}
        join();
    }
};
}} // namespace p60::backend
