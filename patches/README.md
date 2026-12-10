# Patch order

Apply [01-upstream-to-round9.patch](01-upstream-to-round9.patch) to the archive in [source.json](../manifests/source.json). The single consolidated patch captures the final dependency order: pinned upstream, accumulated Pascal/Qwen4 support, restored host/device sources, then R8 and R9 active changes. It is one atomic patch against the original pinned revision. The source manifest lists patch order and checksums. [Build instructions](../docs/BUILD.md).
# Reading the patch

The [optimization map](../docs/OPTIMIZATION_MAP.md) groups the patch by stable optimization IDs and identifies the changed files. Reconstruct `source/` first to read a complete implementation. For an individual CUDA entry, search the patch for its `diff --git` header. To get the complete change outline without applying the patch, run:

```bash
git apply --stat patches/01-upstream-to-round9.patch
```
