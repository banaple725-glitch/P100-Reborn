# Reconstruct the Round 28 source

The release follows the repository's source-patch distribution format. The only target is `build-qwen4-r24-r28-rank-packs`. The first patch is an intermediate dependency. Both patches are required.

1. Start from the official llama.cpp archive at `72a780e6a6b5e64aee96379f67765760003d7948`.
2. Apply [the base Pascal changes](01-upstream-to-round9.patch).
3. Apply [the cumulative SM60 changes through rank-packs](28-sm60-fp16.patch).

Run `python3 scripts/fetch-source.py` in the release root to perform the complete sequence. The script verifies the archive, both patches and the 4,942 reconstructed files against [source.json](../manifests/source.json). One uncompiled editor backup is excluded. No private Git history is required. With an existing source tree, use `python3 scripts/fetch-source.py --verify-only`.

For the changed files, run `git apply --stat patches/28-sm60-fp16.patch`. The [source map](../docs/OPTIMIZATION_MAP.md) identifies entry points. [Build and deployment](../docs/QUICKSTART.md)
