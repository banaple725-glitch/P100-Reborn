# Lab components / 研究组件

[CPU commands / CPU 命令](../REPRODUCE.md) · [Numerical evidence / 数值证据](../CORRECTNESS.md)

| Files / 文件 | Usable scope / 使用范围 |
|---|---|
| [benchmarks](benchmarks/) | Independent position matching, join timing and sharded greedy references. 位置对齐、回包归因和分片贪心参考，可运行所附测试。 |
| [mxfp4](mxfp4/) | Standalone JavaScript references for MXFP4, attention sink and SwiGLU. The Float16Array test needs a compatible runtime. 三组离线对照，无模型输入。 |
| [prototypes](prototypes/) | The Python attention reference runs on a CPU. The FP16 GEMV and attention kernels require a CUDA host. Host staging has its own device assumptions. Python 注意力参考可独立运行。CUDA 核及中转样例另需相应设备。 |
| [S01](s01/state.py) | Library functions for immutable snapshot scope and fallback after failed restore. Caller supplies data, device operations and callbacks. 不可变快照选择与失败后重算，需调用方提供状态、设备操作和回调。 |
| [S02](s02/transfer.cpp) | Experimental Linux hook for ggml tensor upload. Requires compatible shared ggml symbols and the caller’s memory lifetimes. No activation in native benchmarks. Linux 传输实验，需要匹配的 ggml 动态符号及同步调用语义。正式原生测量不启用该钩子。 |
| [S05](s05/ordered.cpp) | Fixed-order CPU routines. The FP16 dense routine assumes an even output width and an input width divisible by four. Uses AVX2 and F16C. No original model arrays. 固定序 CPU 例程，半精度稠密入口要求输出宽度为偶数，输入宽度是 4 的倍数。未含原始数组。 |

The S02 and S05 translation units were cross-compiled to Linux x86-64 CPU objects. They were not linked or run as model components. S03, S04, S06 and G01-R remain evidence topics. The private harness, device discovery, reference arrays and original requests are excluded.

S02、S05 已交叉编译成 Linux x86-64 CPU 目标文件，未链接或作为模型组件运行。其余阶段保留实验结论，不提供依赖私有宿主、设备探测、参考数组或原始请求的片段。
