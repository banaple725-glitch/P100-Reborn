# Changelog

## v1.0.1

- Restore the historical model via ggml-org's pinned public BF16 archive, with resumable model preparation, local input reuse and a checkpoint alternative.
- Document native and fallback FP32 tensor handling. Add toolchain checks and an explicit frozen-source build mode.
- Publish sanitized stream timing and hardware summaries, and add lightweight CPU-only release and source replay checks.
- Keep the v1.0.0 inference patch, official benchmark and stable optimization IDs. [Release notes](RELEASE_NOTES.md)

## v1.0.0

First P100-Reborn release. Packages the frozen R9 G source, build recipe and runtime preset, with the formal 256K measurements, a short smoke probe and an independent synthetic workload. See [release notes](RELEASE_NOTES.md) and the [optimization history](docs/OPTIMIZATION.md).
