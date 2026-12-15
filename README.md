# P100-Reborn · Pascal Extreme Inference Engine

[简体中文](README_CN.md) · [Русский](README_RU.md) · [Build and run](docs/QUICKSTART.md) · [Benchmark data](docs/BENCHMARK.md) · [CUDA source map](docs/OPTIMIZATION_MAP.md)

**85.635364 tok/s** median single-user decode on **10 × NVIDIA Tesla P100 PCIe** with **Qwen4-35B-A3B**. All three long tasks exceeded 85 tok/s with **262,144 actual input tokens** apiece. The median rose **18.40%** from Round 27's 72.324346 tok/s.

P100-Reborn specializes llama.cpp for Pascal SM 6.0. It generates one autoregressive token at a time with full, unquantized FP16 weights, FP16 KV and the original per-operator accumulation precision. Native FP32 tensors stay FP32. Every cross-GPU transfer goes through explicit CPU staging. No P2P, NVLink, PXA, MTP or speculative decoding.

## Round 28 results

| Long task | Output tokens | Decode (tok/s) | Same-session control | Slowest 128-token window |
| --- | ---: | ---: | ---: | ---: |
| Handover | 2,830 | 85.821512 | 84.632696 | 83.174050 |
| Capacity | 3,132 | 85.319266 | 84.573138 | 82.873323 |
| Drill | 3,177 | 85.635364 | 84.797246 | 83.160335 |
| **Median** | | **85.635364** | **84.632696** | |

Each request reused 261,756 cached tokens and evaluated 388 more. All three retrieved the target, emitted the completion marker and stopped at natural EOS without truncation. Timing starts at the first token-bearing stream event and excludes prefill and time to first token. The median corresponds to **11.677419 ms/token**. Peak sampled memory on any one GPU was **14,922 MiB**.

The last change gained 1.002668 tok/s over its session control. The new build spent more samples at 1,328 MHz under identical application clocks. Natural boost and different output lengths contribute to the observed variation. No clock correction was applied. Individual windows dipped below 85 tok/s. [Protocol and clock samples](docs/BENCHMARK.md) · [Limitations](docs/LIMITATIONS.md)

![Measured decode medians for 34 formal milestones from R24 to R28](benchmarks/history.svg)

[34 milestones](benchmarks/results/history.csv) · [72 Round 28 comparisons](benchmarks/results/r28-comparisons.csv) · [Final measurements](benchmarks/results/formal-r28.json)

## Run the frozen engine

The sole release build is `build-qwen4-r24-r28-rank-packs`. The [two source patches](patches/README.md) and pinned llama.cpp archive reconstruct 4,942 files. Weights are obtained separately. On a prepared Linux x86-64 host with Python 3.12+, CUDA 12.6 and ten available P100s, follow the [quickstart](docs/QUICKSTART.md). Allow about 334 GB of free disk space for the default model preparation.

```bash
git clone --branch v1.1.0 https://github.com/banaple725-glitch/P100-Reborn.git
cd P100-Reborn
bash scripts/check-env.sh
bash scripts/build.sh --frozen
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ./source/gguf-py
bash scripts/prepare-model.sh
export CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7,8,9,0
numactl --cpunodebind=0 bash scripts/serve.sh models/Qwen4-35B-A3B-FP16.gguf slots
```

Adapt the GPU order and CPU node to your topology. Once the loopback server is ready, run `python3 benchmarks/scripts/synthetic_256k.py` from the repository in a second terminal. It exercises the measurement method with public synthetic inputs. The original corpus and snapshots remain private.

## How one token moves through the system

- **Attention** shares each query across four warps. Every real column participates in selection. A 128-bin count narrows the rank boundary, then full FP32 keys resolve close scores and ties.
- **Experts** use the live top eight routes and the shared expert. Three helper partitions send results through pinned host pages. The owner consumes them in the original order.
- **Scheduling** overlaps independent projections, splits transfers by consumer and reuses local CUDA graphs. The host still schedules the main graph and combines results from eight vocabulary shards. Executor V2 covers part of the model.

[Architecture](docs/ARCHITECTURE.md) · [SM60 optimizations](docs/OPTIMIZATION.md) · [Hardware](docs/HARDWARE.md) · [Build](docs/BUILD.md) · [Model and precision](docs/REPRODUCIBILITY.md)

## Attribution

[MIT license](LICENSE) · [Upstream contributions](NOTICE) · [Third-party dependencies and design references](third_party/README.md) · [Release notes](RELEASE_NOTES.md)
