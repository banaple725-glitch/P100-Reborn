# Implemented optimizations

Use the [optimization map](OPTIMIZATION_MAP.md) to find the source files, dependencies, evidence and migration constraints for each retained optimization. Short-run and profiling measurements have their own scope and cannot be added together.

## Integration history

- Early rounds established the GP100/QSA fast paths and sharded output head. The eight-shard configuration was restored in R8 alongside host prefetch.
- R3–R5 added measured fusions and moved transfers off the blocking path. R6 recovered the host source and single-copy event change. R7 recovered the device source and established the stable base. The two-row hyperconnection candidate and parallel QSA scan lacked end-to-end gain and were excluded from the frozen configuration.
- R8 combined vectorized MoE, host pool bookkeeping and the recovered preset. Its formal median was 48.7001 tok/s.
- R9 combined fused MoE down/reduction with runtime-proven QSA metadata and host generation. Its formal median was 50.1506 tok/s, a cross-session gain of 1.4505 tok/s over R8. Generation lengths differed.
- R10 froze R9 G. The narrow GEMV and MoE load-cache experiments passed scoped comparisons and lost speed across compared short runs. QSA indexer direct writeback raised an illegal memory access during diagnostics. Those R10 candidates are outside the release patch.

Some historical branches remain in the frozen source behind existing flags. The [frozen runtime configuration](../configs/example/r9-g.json) defines the measured selection. The [patch order](../patches/README.md) replaces the laboratory chain of generated trees and objects.
