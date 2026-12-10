# Tesla P100 Refuses to Die.

**Even $80 GPUs Can Run Modern MoE LLMs.**

**10× NVIDIA Tesla P100 | Qwen4-35B-A3B | Full FP16 | 256K Context | 50.15 tok/s**

**ZERO QUANTIZATION. ZERO P2P. ZERO SPECULATIVE DECODING.**

[简体中文](README_CN.md) · [Русский](README_RU.md)

P100-Reborn extends llama.cpp to run a modern 35B mixture-of-experts model on ten Pascal GPUs with a fully populated 262,144-token context, unquantized FP16 weights and FP16 KV cache. These cards cost about **$80 each** when purchased, or **$800 for the GPUs alone**. Historical prices exclude the server and do not reflect current prices.

## Quick start

Clone using the repository's Code menu, then run the following from the checkout. The build fetches the fixed upstream and applies the release patch. Obtain a compatible FP16 GGUF using the [model guide](docs/REPRODUCIBILITY.md).

```bash
bash scripts/build.sh
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9
bash scripts/serve.sh --smoke models/Qwen4-35B-A3B-FP16.gguf slots
```

In a second terminal, run `python3 benchmarks/scripts/smoke.py`. For the full benchmark, restart without `--smoke` and run `python3 benchmarks/scripts/synthetic_256k.py`. [Step-by-step instructions](docs/QUICKSTART.md)

## Requirements

Linux x86-64, a Pascal-compatible NVIDIA driver, and CUDA Toolkit with SM 6.0 support. The reference build used CUDA 12.6, GCC 13, CMake 3.28 and Ninja. Source preparation needs Python 3.12. The formal runs used ten P100s on a dual-socket server with asymmetric 3+1 DIMM population and host-staged PCIe transfers. [Build](docs/BUILD.md) · [GPU selection, memory and disk](docs/HARDWARE.md)

## Performance

| Formal run | Single-stream decode tok/s |
| --- | ---: |
| Handover | 49.7897 |
| Capacity | 50.1792 |
| Drill | 50.1506 |
| Median | **50.1506** |

All three runs passed retrieval, completion-marker and natural EOS checks. Decode timing excludes prefill and time to first token. An early implementation reached roughly **23 tok/s** in historical testing. Strictly comparable conditions could not be established. [Protocol](docs/BENCHMARK.md) · [Formal aggregates](benchmarks/results/formal-r9-g.json)

## What changed in llama.cpp

One patch freezes `build-qwen4-r9-g` on llama.cpp commit `72a780e6a6b5e64aee96379f67765760003d7948`. GP100 vectorized FP16 GEMV accelerates weight reads. Fused MoE kernels preserve ordered expert reduction. An eight-shard vocabulary head and asynchronous host staging improve cross-card scheduling. Compact QSA metadata reduces host-to-device traffic at long context.

[Architecture](docs/ARCHITECTURE.md) · [Optimization map and migration](docs/OPTIMIZATION_MAP.md) · [Agent guide](AGENTS.md) · [Release notes](RELEASE_NOTES.md)

## Limits and roadmap

The public benchmark uses synthetic text. The original BF16 GGUF is unavailable at its pinned URL. The public checkpoint route is documented and byte identity with the historical weights remains unverified. Formal measurements cover this hardware, model and single-stream workload.

**Full FP16 is our baseline, not our performance ceiling.**

Balanced memory channels, quantization and aggressive MTP remain research directions. **100+ tok/s** is a challenge target for MTP. Speed gains from MTP, quantization and hardware upgrades remain unmeasured. [Limitations](docs/LIMITATIONS.md) · [Roadmap](docs/ROADMAP.md)

## License and contributions

MIT for the release patch and upstream engine. The separately obtained Qwen checkpoint uses Apache-2.0. [LICENSE](LICENSE) · [Attribution](NOTICE) · [Contributing](CONTRIBUTING.md)
