# Tesla P100 Refuses to Die.

**Even $80 GPUs Can Run Modern MoE LLMs.**

**10× NVIDIA Tesla P100 | Qwen4-35B-A3B | Full FP16 | 256K Context | 50.15 tok/s**

**ZERO QUANTIZATION. ZERO P2P. ZERO SPECULATIVE DECODING.**

[简体中文](README_CN.md) · [Русский](README_RU.md) · [Quickstart](docs/QUICKSTART.md)

A decade-old GPU architecture and a modern mixture-of-experts model. P100-Reborn decodes a 35B-parameter model on ten Tesla P100s with unquantized weights, an FP16 KV cache and a fully populated 262,144-token context. These cards originally cost about **$80 each**, or **$800 for the GPUs alone**. Those are historical purchase prices. The server and other components cost extra.

| Formal long run | Decode tok/s |
| --- | ---: |
| Handover | 49.7897 |
| Capacity | 50.1792 |
| Drill | 50.1506 |
| Median | **50.1506** |

All three runs passed retrieval and completion-marker checks and ended at natural EOS. A historical implementation ran at roughly **23 tok/s**. Equivalent measurement conditions could not be established. [Benchmark method](docs/BENCHMARK.md) · [Full-precision aggregate data](benchmarks/results/formal-r9-g.json)

## And we haven't even fixed the hardware bottlenecks

The dual-socket host used asymmetric 3+1 DIMM population. The GPUs exchanged tensors through host memory over PCIe. Memory bandwidth and NUMA placement may constrain throughput.

## 50 tok/s is only the beginning

The [research roadmap](docs/ROADMAP.md) records the unmeasured 100+ tok/s MTP target. The performance gains from quantization and hardware changes remain unmeasured.

The frozen release ships a pinned llama.cpp patch, an independent Linux CUDA build, a local launcher and a synthetic 256K test. [Optimization guide](docs/OPTIMIZATION.md) · [Model acquisition and reproducibility](docs/REPRODUCIBILITY.md) · [License and credits](NOTICE) · [Release notes](RELEASE_NOTES.md)
