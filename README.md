# Tesla P100 Refuses to Die.

**Even $80 GPUs Can Run Modern MoE LLMs.**

**10× NVIDIA Tesla P100 | Qwen4-35B-A3B | Full FP16 | 256K Context | 50.15 tok/s**

**ZERO QUANTIZATION. ZERO P2P. ZERO SPECULATIVE DECODING.**

[简体中文](README_CN.md) · [Русский](README_RU.md)

P100-Reborn extends llama.cpp to run a modern 35B mixture-of-experts model on ten Pascal GPUs with a fully populated 262,144-token context, unquantized FP16 weights and FP16 KV cache. These cards cost about **$80 each** when purchased, or **$800 for the GPUs alone**. Historical prices exclude the server and do not reflect current prices.

## Quick start

Clone the release and run the environment check, frozen build and model preparation. Install the prerequisites listed by the [environment guide](docs/BUILD.md). The model step checks SHA-256 and can resume interrupted downloads.

```bash
git clone --branch v1.0.1 https://github.com/banaple725-glitch/P100-Reborn.git
cd P100-Reborn
bash scripts/check-env.sh
bash scripts/build.sh --frozen
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ./source/gguf-py
bash scripts/prepare-model.sh
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9
bash scripts/serve.sh --smoke models/Qwen4-35B-A3B-FP16.gguf slots
```

Run `python3 benchmarks/scripts/smoke.py` in a second terminal. For full-context measurement, restart without `--smoke` and use the synthetic client.

```bash
python3 benchmarks/scripts/synthetic_256k.py
```

[Detailed quickstart](docs/QUICKSTART.md) · [Existing models and disk requirements](docs/REPRODUCIBILITY.md)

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

The historical BF16 file is available from a pinned ggml-org archive. The frozen model contains 558 FP16 and 324 native FP32 tensors. The separate public checkpoint route and synthetic benchmark have yet to be verified end to end. Formal measurements cover this hardware, model and single-stream workload.

**Full FP16 is our baseline, not our performance ceiling.**

Balanced memory channels, quantization and aggressive MTP remain research directions. **100+ tok/s** is a challenge target for MTP. Speed gains from MTP, quantization and hardware upgrades remain unmeasured. [Limitations](docs/LIMITATIONS.md) · [Roadmap](docs/ROADMAP.md)

## License and contributions

MIT for the release patch and upstream engine. The separately obtained Qwen checkpoint uses Apache-2.0. [LICENSE](LICENSE) · [Attribution](NOTICE) · [Contributing](CONTRIBUTING.md)
