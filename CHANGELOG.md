# Changelog

## v1.1.0 · Round 28

- Freeze `build-qwen4-r24-r28-rank-packs` with exact rank selection, three expert partitions and host-mediated asynchronous returns.
- Publish the 85.635364 tok/s formal median, all valid Round 28 comparisons and a curve of R24–R28 milestones.
- Use two ordered patches and isolate patch application from the enclosing Git checkout. Preserve the historical model preparation path.
- Replace the active R9 evidence and preset with the Round 28 release. The earlier tree remains available at [v1.0.1](https://github.com/banaple725-glitch/P100-Reborn/tree/v1.0.1). [Round 28 notes](RELEASE_NOTES.md)

## v1.0.1

- Restore the historical model via ggml-org's pinned public BF16 archive, with resumable model preparation, local input reuse and a checkpoint alternative.
- Document native and fallback FP32 tensor handling. Add toolchain checks and an explicit frozen-source build mode.
- Publish sanitized stream timing and hardware summaries, and add lightweight CPU-only release and source replay checks.
- Keep the v1.0.0 inference patch, official benchmark and stable optimization IDs. [Release notes](https://github.com/banaple725-glitch/P100-Reborn/releases/tag/v1.0.1)

## v1.0.0

First P100-Reborn release. Packages the frozen R9 G source, build recipe and runtime preset, with the formal 256K measurements, a short smoke probe and an independent synthetic workload. See [release notes](https://github.com/banaple725-glitch/P100-Reborn/releases/tag/v1.0.0) and the [optimization history](docs/OPTIMIZATION.md).
