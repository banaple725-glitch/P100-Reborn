## Pascal Extreme Inference Engine · Round 28

**85.635364 tok/s** median single-stream decode on **10 × NVIDIA Tesla P100 PCIe** running **Qwen4-35B-A3B**, up **18.40%** from R27's 72.324346 tok/s. The sole frozen build is `build-qwen4-r24-r28-rank-packs`.

| Task | Input tokens | Generated | Decode tok/s | Minimum over 128 tokens |
| --- | ---: | ---: | ---: | ---: |
| Handover | 262,144 | 2,830 | 85.821512 | 83.174050 |
| Capacity | 262,144 | 3,132 | 85.319266 | 82.873323 |
| Drill | 262,144 | 3,177 | 85.635364 | 83.160335 |

All three tasks passed retrieval and completion checks and reached natural EOS. Each reused 261,756 cached tokens and evaluated 388 additional tokens. Decode timing excludes prefill and the first token-bearing event. Sampled peak memory reached **14,922 MiB** on one GPU.

Full unquantized FP16 weights, native FP32 tensors, FP16 KV and original accumulation precision. Single-user, one-token autoregression. Explicit CPU staging. No P2P, NVLink, PXA, MTP or speculative decoding.

The last paired control measured 84.632696 tok/s. The new build sampled higher boost clocks more often and output lengths varied. Results are unadjusted. Executor V2 handles selected paths while the host still coordinates the main graph.

### Contents

- Pinned llama.cpp source with two ordered patches, per-file hashes and the measured SM60 preset
- CUDA build, model preparation and loopback launcher
- Synthetic benchmark client, 72 valid paired comparisons and 34 historical milestones
- English and Chinese guides, architecture, known limits, third-party notices and license files

[English](https://github.com/banaple725-glitch/P100-Reborn/blob/v1.1.0/README.md) · [中文](https://github.com/banaple725-glitch/P100-Reborn/blob/v1.1.0/README_CN.md) · [Build and run](https://github.com/banaple725-glitch/P100-Reborn/blob/v1.1.0/docs/QUICKSTART.md) · [Measurements](https://github.com/banaple725-glitch/P100-Reborn/blob/v1.1.0/docs/BENCHMARK.md)

Download `P100-Reborn-v1.1.0.zip` and its `.sha256` companion. Run `sha256sum -c P100-Reborn-v1.1.0.zip.sha256` from their directory. Extract the ZIP and run `sha256sum -c SHA256SUMS` inside its root. Build preparation retrieves the pinned upstream archive. Weights, private prompts, snapshots and raw logs are excluded. The public workload reproduces the protocol with independent inputs.
