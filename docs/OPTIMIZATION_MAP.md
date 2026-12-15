# Round 28 source index

Reconstruct the [two patches](../patches/README.md) first. The following paths are under `source/ggml/src/ggml-cuda/` unless stated otherwise. Use the [measured preset](../configs/example/rank-packs.json) alongside the [execution overview](ARCHITECTURE.md).

| Path | Files | What to look for |
| --- | --- | --- |
| Exact selection | `top-k.cu`, `sm60_radix_tiles.cuh`, `sm60_byte_final.cuh` | `QWEN4_R28_RANK_PACKS`, full-key finish and radix fallback |
| Scoring | `lightning-indexer.cu`, `sm60_live_extent.cuh`, `sm60_xor_ranges.cuh` | `QWEN4_R28_QUERY_SLAB`, row bounds and query exchange |
| QKV and cache | `fusion.cu`, `sm60_pool_rotate.cuh`, `sm60_qsa_inputs.cuh` | `QWEN4_R28_GATE_DMA` and `QWEN4_R28_ROTARY_PLAN` |
| Projection returns | `sm60_relay_plan.cuh`, `sm60_bridge_graph.cuh`, `sm60_split_receipt.cuh` | Plan identity and completion events |
| GDN and residuals | `gated_delta_net.cu`, `sm60_gdn_grid.cuh`, `sm60_hc_ingress.cuh`, `sm60_residual_grid.cuh` | State updates, input publication and ordered reductions |
| Expert routing | `topk-moe.cu`, `sm60_route_warp.cuh`, `sm60_slot_map.cuh` | Live winners and assignment to partitions |
| Expert returns | `r9_down.cuh`, `sm60_scatter_bank.cuh`, `sm60_fp32_glu.cuh` | `QWEN4_R28_SCATTER_BANDS`, host return pages and shared expert |
| Vocabulary | `mmvf.cu` | `QWEN4_R28_HEAD_RECEIPT` and local sampling |
| Host scheduling | `source/ggml/src/ggml-backend.cpp`, `source/tools/server/server-queue.cpp` | Input publication, copy dependencies and `QWEN4_R28_DEMAND_QUEUE` |

## Earlier optimization IDs

The entries below describe the first patch and its historical diagnostics. Their timings are excluded from the Round 28 score.

### P100-01 · Dense FP16 GEMV

- **Problem and implementation** — Weight-read bandwidth and kernel launch cost dominate eligible dense projections. Use vector FP16 loads and inline activation packing with the reference reduction order.
- **Source files** — `ggml/src/ggml-cuda/gp100-dense-gemv.cuh`, `ggml/src/ggml-cuda/mmvf.cu`, `ggml/src/ggml-cuda/ggml-cuda.cu`.
- **Dependencies and hardware** — GP100 dispatch, FP16 weights, compatible width, alignment and decode shape. Unsupported shapes use the generic path.
- **Measured benefit and correctness** — 32,564 exact projection comparisons in the R3 gate. One 12,288-row kernel had a median of 87.55 µs in the R9 trace, about 575 GB/s of logical weight traffic. No standalone release speedup was measured.
- **Portability and limits** — Retune tile geometry and vector loads while retaining rounding and reduction semantics. Kernel-trace timing does not predict end-to-end speed.

### P100-02 · Routed MoE vectorization and fusion

- **Problem and implementation** — Gate/up loads and intermediate expert outputs consume bandwidth. Vectorize gate/up, materialize FP16 activations after FP32 arithmetic and fuse down projection with ordered eight-expert reduction inside a CTA.
- **Source files** — `ggml/src/ggml-cuda/mmvf.cu`, `ggml/src/ggml-cuda/r8_moe_vector.cuh`, `ggml/src/ggml-cuda/r9_down.cuh`, `ggml/src/ggml-cuda/r9_down_match.cuh`, `ggml/src/ggml-cuda/ggml-cuda.cu`.
- **Dependencies and hardware** — GP100, eligible tensor shapes and runtime expert IDs. R9 x mode depends on the R8 gate/up output and its FP16 materialization boundary.
- **Measured benefit and correctness** — Vector gate/up saved 0.415–0.468 ms/token in R8 controlled short runs. R9 x passed 5,684 comparisons each covering 16,384 expert results and 2,048 merged results. R9's formal improvement is combined.
- **Portability and limits** — Retain Half2 accumulation, first contribution rounding and seven ordered FMAs when porting this path. Other shapes can take the generic path.

### P100-03 · Eight-shard vocabulary head

- **Problem and implementation** — One device's head is weight-bandwidth limited. Split vocabulary rows into eight ranges and combine per-shard greedy argmax where eligible.
- **Source files** — `ggml/src/ggml-cuda/mmvf.cu`, `src/llama-graph.cpp`, `src/llama-sampler.cpp`, `common/sampling.cpp`.
- **Dependencies and hardware** — Uses host staging (P100-04) and the compatible sampler (P100-07). Device order, available VRAM and sampling mode affect eligibility.
- **Measured benefit and correctness** — Same-build R8 preset recovery measured 46.6899 → 47.5779 tok/s with the shards, then 47.8543 with prefetch. Historical checks covered eight weight partitions and full logits.
- **Portability and limits** — Sharding can help other memory-bound heads. Check merge semantics, fallback sampling paths and transfer overhead on the destination topology.

### P100-04 · Asynchronous host staging

- **Problem and implementation** — Cross-card tensors and host inputs can block on PCIe. Submit input copies early, retain events in the single-copy path and double-buffer large host-staged handoffs.
- **Source files** — `ggml/src/ggml-backend.cpp`, `ggml/src/ggml-cuda/ggml-cuda.cu`.
- **Dependencies and hardware** — Pinned host buffers, correct event ordering and PCIe. The measured path has no GPU peer access. P100-03 and P100-05 use this scheduling path.
- **Measured benefit and correctness** — R5 same-session prefetch A/B went from 47.7586 to 47.9684 tok/s. R3–R5 gates checked 20 single-copy events each.
- **Portability and limits** — Preserve buffer lifetimes and check NUMA placement. Host bandwidth and PCIe contention bound overlap.

### P100-05 · QSA indexer and affine metadata

- **Problem and implementation** — Repeated reads and bulk metadata transfers grow at long context. Reuse pooled K across four score heads, preserve exact Top-K selection and reconstruct runtime-proven affine indices and masks on device.
- **Source files** — `ggml/src/ggml-cuda/lightning-indexer.cu`, `ggml/src/ggml-cuda/top-k.cu`, `ggml/src/ggml-backend.cpp`, `src/llama-memory-hybrid-idx.cpp`, `src/models/qwen4exp.cpp`.
- **Dependencies and hardware** — Uses P100-04 for transfers. Requires compatible QSA layout and proofs from P100-07 pool state. Invalid shapes or failed affine proofs retain the fallback.
- **Measured benefit and correctness** — R9 verified mask/member/representative buffers 1,270 times each, checked reference state 147/142 times and checked direct host generation 145 times. Diagnostic H2D bytes fell 91.4%, including transfers overlapping compute.
- **Portability and limits** — Compact integer metadata can help other PCIe systems. Retain index ordering and Top-K tie semantics. The byte reduction cannot be read as a throughput gain.

### P100-06 · Gated DeltaNet and hyperconnection fusion

- **Problem and implementation** — Small launches and intermediate roundtrips. Fuse eligible GDN gate/state paths and hyperconnection projection epilogues and short chains.
- **Source files** — `ggml/src/ggml-cuda/fusion.cu`, `ggml/src/ggml-cuda/gated_delta_net.cu`, `ggml/src/ggml-cuda/ssm-conv.cu`, `ggml/src/ggml-cuda/ggml-cuda.cu`.
- **Dependencies and hardware** — Qwen4 graph patterns and shape guards. Single-token hyperconnection epilogues and general prefill paths have different eligibility.
- **Measured benefit and correctness** — Combined R3 fusion update went from 47.3267 to 47.4958 tok/s in short runs and passed 8,070 in-kernel GDN comparisons. No isolated gains were measured for each change.
- **Portability and limits** — Preserve fusion guards and rounding. Verify unsupported shapes still select their existing implementations.

### P100-07 · Pool state and sampling

- **Problem and implementation** — Long-context pool statistics and sampler state add repeated work. Fuse eligible pool means, maintain host representative indices incrementally and carry sampler snapshots and native stream tokens.
- **Source files** — `ggml/src/ggml-cuda/fusion.cu`, `src/llama-memory-hybrid-idx.cpp`, `src/llama-context.cpp`, `common/sampling.cpp`, `tools/server/server-context.cpp`.
- **Dependencies and hardware** — Qwen4 hybrid cache and appropriate snapshots. Feeds QSA metadata (P100-05) and supports compatible local argmax sampling (P100-03).
- **Measured benefit and correctness** — R4 mean-chain update went from 47.5043 to 47.7236 tok/s in same-session short tests with 3,024 exact comparisons. R8 host bookkeeping gave small short-test gains with overlapping samples. Formal tasks passed retrieval, marker and EOS checks.
- **Portability and limits** — Match recurrent-state restore and sampler semantics before porting. Whole-generation bitwise reproducibility and behavior on modified weights remain unverified.
