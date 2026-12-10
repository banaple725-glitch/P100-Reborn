# P100-Reborn developer guide

P100-Reborn packages the frozen `build-qwen4-r9-g` implementation for single-stream FP16 Qwen4 MoE inference on ten Tesla P100s. The v1.0.0 patch pins llama.cpp at `72a780e6a6b5e64aee96379f67765760003d7948`.

## Where to start

| Path | Purpose |
| --- | --- |
| [manifests/source.json](manifests/source.json) | Upstream archive digest, patch order and reconstructed file hashes |
| [manifests/model.json](manifests/model.json) | Pinned historical model archive and checkpoint alternative |
| [patches/](patches/) | Consolidated dependency-ordered diff. Reconstructed files live in ignored `source/`. |
| [scripts/](scripts/) | Source fetch, CUDA build, model conversion and local server launcher |
| [configs/example/r9-g.json](configs/example/r9-g.json) | Measured preset. Keep it intact when adding alternative configurations. |
| [benchmarks/](benchmarks/) | Short smoke probe, public synthetic 256K client and formal aggregate data |
| [docs/OPTIMIZATION_MAP.md](docs/OPTIMIZATION_MAP.md) | Optimization IDs, file paths, dependencies, evidence and migration constraints |

## Build and run

Run `bash scripts/check-env.sh` for prerequisites, then `bash scripts/build.sh --frozen` to verify or prepare source and build SM 6.0 CUDA llama-server with no peer copies. Normal builds allow edited source. Install `source/gguf-py` in a virtual environment and run `bash scripts/prepare-model.sh` to verify and convert the archived model. See the [build guide](docs/BUILD.md) and [model guide](docs/REPRODUCIBILITY.md).

Set `CUDA_VISIBLE_DEVICES` for the local PCIe topology and run `bash scripts/serve.sh MODEL.gguf slots`. Use `--smoke` before the model path for 4,096 context capacity, then run `python3 benchmarks/scripts/smoke.py`. Use the default 266,752 capacity for `python3 benchmarks/scripts/synthetic_256k.py`. Run these clients in a second shell once ready. [Quickstart](docs/QUICKSTART.md) · [Model preparation](docs/REPRODUCIBILITY.md)

## Working on the implementation

- Start in the optimization map before editing generated source. Host staging and event ordering serve the output head and QSA transfer paths. The QSA scheduler relies on models producing compatible runtime metadata. MoE down fusion relies on the gate/up FP16 materialization boundary.
- Preserve data-driven routing and indices, shape/alignment eligibility, FP32 and FP16 conversion boundaries, reduction order, Top-K tie order, and host buffer lifetime. Keep generic fallbacks for unsupported shapes and hardware.
- The formal metric uses client-observed token-bearing SSE events, excluding prefill and time to first token. Preserve the single-stream protocol and separately report correctness, performance, and workloads. [Benchmark method](docs/BENCHMARK.md)
- Ten SM 6.0 cards, FP16 KV, one sequence, P2P and speculation off are the measured configuration. Clock and NUMA policy are operator-controlled. [Hardware](docs/HARDWARE.md)
- R10 narrow GEMV and MoE load-cache changes lost speed. QSA direct writeback failed with illegal memory access. Additional core affinity, two-row hyperconnection and parallel QSA scanning lacked demonstrated end-to-end benefit. Treat [integration history](docs/OPTIMIZATION.md) as evidence before revisiting them.
- Keep source modifications reproducible as a patch and update the relevant checksum manifest with the intended changes. Keep private data, credentials, binary weights, snapshots, raw logs and generated build paths out of contributions. [Contributing](CONTRIBUTING.md) · [License](NOTICE)
- Use the [patch reading guide](patches/README.md) to inspect one module at a time. Stage intended files, run `python3 scripts/check-release.py --write-checksums` and stage the refreshed manifest. Run the check without that flag to validate release files. Add `--replay-source` for a CPU-only source check.
