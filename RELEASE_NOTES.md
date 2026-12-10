# Tesla P100 Refuses to Die — The First Public Release

P100-Reborn packages the frozen `build-qwen4-r9-g` inference implementation for Pascal GPUs. Ten Tesla P100s decoded an unquantized Qwen4-35B-A3B model at **50.1506 tok/s median** across three formal runs with FP16 KV and a fully populated 262,144-token context.

| Formal test | Decode tok/s |
| --- | ---: |
| Handover | 49.7897 |
| Capacity | 50.1792 |
| Drill | 50.1506 |

Each run passed retrieval, completion marker and natural EOS checks. The dual-socket PCIe system used asymmetric 3+1 DIMM population and pinned host-memory transfers, with P2P, MTP and speculative decoding disabled.

The release combines GP100 FP16 GEMV and vector loads, fused routed MoE, an eight-shard vocabulary head, asynchronous host staging with event ordering, and runtime-proven QSA index and pool metadata. The single patch applies to a pinned llama.cpp commit. [Implementation and evidence](docs/OPTIMIZATION.md)

Follow the [quickstart](docs/QUICKSTART.md) to build with CUDA 12.6 and launch with your own model. Use the short smoke test to confirm basic generation and the [synthetic 256K workload](docs/BENCHMARK.md) to check full-context correctness and decode timing. The original payload and snapshot remain private. The historical BF16 GGUF is currently unavailable at its pinned URL. The conversion route from the [public checkpoint](docs/REPRODUCIBILITY.md) has yet to be validated against the historical digest.

Round 10's narrow GEMV and MoE cache-policy changes passed scoped checks and lost speed on the compared short runs. The indexer direct-writeback experiment failed with a CUDA illegal memory access. The frozen release carries the validated R9 path. Future investigation is tracked in the [roadmap](docs/ROADMAP.md).
