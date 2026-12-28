#include "ggml-backend.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <map>
#include <thread>
#include <vector>

using Timer = std::chrono::steady_clock;
struct Batch {
    std::vector<ggml_tensor *> tensors;
    std::vector<size_t> offsets, sizes, src;
    size_t bytes = 0;
    double ms = 0;
};

// Only loaded in an isolated server. Source bytes remain owned by the synchronous caller.
extern "C" void ggml_backend_tensor_set_n(ggml_tensor * const * t, const void * data,
        const size_t * off, const size_t * sz, const size_t * src, size_t n) {
    static auto original = reinterpret_cast<decltype(&ggml_backend_tensor_set_n)>(
        dlsym(RTLD_NEXT, "ggml_backend_tensor_set_n"));
    if (!original) std::abort();
    const auto begin = Timer::now();
    size_t total = 0;
    for (size_t i=0; i<n; ++i) total += sz[i];
    if (total < (32u<<20)) return original(t,data,off,sz,src,n);
    std::map<ggml_backend_buffer_type_t,Batch> groups;
    for (size_t i=0; i<n; ++i) {
        auto buf = (t[i]->view_src ? t[i]->view_src : t[i])->buffer;
        if (!buf || strncmp(ggml_backend_buffer_name(buf),"CUDA",4))
            return original(t,data,off,sz,src,n);
        auto &g = groups[ggml_backend_buffer_get_type(buf)];
        g.tensors.push_back(t[i]);
        g.offsets.push_back(off[i]);
        g.sizes.push_back(sz[i]);
        g.src.push_back(src[i]);
        g.bytes += sz[i];
    }
    const bool parallel = groups.size()>1 && getenv("S02_PARALLEL");
    if (parallel) {
        std::vector<std::thread> threads;
        for (auto &entry:groups) {
            threads.emplace_back([data,g=&entry.second] {
                const auto start = Timer::now();
                original(g->tensors.data(),data,g->offsets.data(),g->sizes.data(),g->src.data(),g->src.size());
                g->ms = std::chrono::duration<double,std::milli>(Timer::now()-start).count();
            });
        }
        for (auto &th:threads) th.join();
    } else original(t,data,off,sz,src,n);
    double longest=0;
    for (auto &entry:groups) if (entry.second.ms>longest) longest=entry.second.ms;
    fprintf(stderr,"S02_H2D bytes=%zu groups=%zu parallel=%d wall_ms=%.3f longest_ms=%.3f\n",
            total,groups.size(),parallel,std::chrono::duration<double,std::milli>(Timer::now()-begin).count(),longest);
}
