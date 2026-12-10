# Patch order

Apply [01-upstream-to-round9.patch](01-upstream-to-round9.patch) to the archive in [source.json](../manifests/source.json). The single consolidated patch captures the final dependency order: pinned upstream, accumulated Pascal/Qwen4 support, restored host/device sources, then R8 and R9 active changes. It is one atomic patch against the original pinned revision. The source manifest lists patch order and checksums. [Build instructions](../docs/BUILD.md).
