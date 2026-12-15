# P100-Reborn developer guide

The sole Round 28 release target is `build-qwen4-r24-r28-rank-packs` on ten Pascal SM60 cards. The [source manifest](manifests/source.json) pins upstream and both patches. Read the [source map](docs/OPTIMIZATION_MAP.md) before changing kernels or the [runtime preset](configs/example/rank-packs.json).

Use [the quickstart](docs/QUICKSTART.md) for build and launch. `bash scripts/build.sh --frozen` verifies reconstructed source. A normal build allows edited source. Keep changes in reproducible patches and update the affected file digests. The generated `source/` tree is ignored.

Preserve the per-operation accumulation type, reduction order, FP16 conversion boundaries, dynamic routes, rank ties, host staging and event lifetimes. Keep the [measurement protocol](docs/BENCHMARK.md) separate from smoke, synthetic and diagnostic results. Keep model files, slots, credentials, private settings and raw logs out of commits.

For packaging from a Git checkout, stage the intended files and use `python3 scripts/check-release.py --write-checksums` before staging the resulting `SHA256SUMS`. See [attribution](NOTICE) and [contributing](CONTRIBUTING.md).
