# Pascal SM60 optimization notes

At a batch size of one, each projection reads many weights for a single activation. GP100 provides HBM2 and packed FP16 operations. This implementation uses aligned loads, warp shuffles, shared memory and explicit synchronization. It requires no Tensor Core instructions. The objective is to reduce the time a consumer spends waiting for data while preserving each operation's arithmetic.

## What changed

| Path | SM60 implementation | Invariant |
| --- | --- | --- |
| Dense and expert projections | Vector FP16 weight reads, inline activation packing and separate Gate / Up panels. Eligible Down kernels use packed half arithmetic. | Maintain the reference FP32 or half2 accumulation lanes and rounding boundaries. |
| Hyperconnections | Write the activation in the order consumed by expansion weights. Reuse the ordered mixture across residual planes in a cooperative grid when all blocks can be resident. | Keep both warp reductions and all four residual planes. |
| Router | Keep candidates in warp registers and select the actual top eight. Route metadata identifies the rank and local expert. | Lower IDs win equal scores. Preserve normalization and rank order. |
| GDN and QSA | Publish inputs once and return the pieces on separate streams. Reuse local plans when their addresses match. | Wait for each producer before using its output. |
| QSA scoring | Four warps share a contiguous FP32 query read. Use the native 128-dimensional key pool, live extent and proven affine mappings. | Maintain the scoring butterfly and logical row set. |
| Output and queue | Collect eight shard results. Defer a lone internal continuation under the queue lock. | Retain sampler, streaming and stop semantics. |

## How rank-packs finds the exact cutoff

The previous cutoff only centers a set of 128 bins. Each current column still contributes to selection. For the specialized top-512 path, 64 blocks count high words of ordered FP32 keys. Each block can cap a contribution at 512. A paired 16-bit counter therefore reaches at most 32,768, so addition cannot carry into its neighbor.

A warp locates the bin containing the requested rank. An interior, unsaturated bin with fewer than 512 entries can use the fast finish. Strict winners stay selected. The remaining entries are ordered using the low bits of the original keys and original column positions. An edge bin, missing boundary or saturation sends the current scores through the full radix passes. No earlier token's winning set is reused.

Separate correctness instrumentation compared thresholds, final histograms, tie order and selected columns 1,270 times. The first 1,000 observations included 928 direct boundary resolutions. Instrumented passes are excluded from the formal decode rates.

## Where time went

Separate hardware-counter runs measured 6.978435 GB read and 0.100439 GB written per generated token across ten GPUs, versus 6.984055 and 0.118812 GB for R27. These are decimal byte counts. The counter windows, timing traces and formal requests were separate. Similar aggregate read volume can coexist with faster execution when transfers overlap and consumers wait less.

In the trace comparison with the preceding build, scoring and selection across ten QSA layers took 0.132176 ms less. The formal paired difference was 0.138346 ms/token. Different windows and clock distributions prevent a causal decomposition. The trace left 212 CUDA waits without a unique source.

## History and negative results

R8 and R9 established vector MoE, host pool bookkeeping and proven row mappings. R15–R19 specialized projections, history and residuals. R22–R23 split experts between the owner and a helper. R24–R26 added local graphs, paired projections, host copy plans and cache updates. R27 advanced warp routing and independent projections. R28 brought three helper partitions, earlier returns and exact rank selection together.

The first fixed-span trial reduced periodic overhead but lost 0.173198 tok/s against its control. A QSA relay trial lost 0.234335 tok/s in the long test. These cases illustrate why the [complete comparison table](../benchmarks/results/r28-comparisons.csv) includes regressions. The [curve](../benchmarks/history.svg) uses promoted formal builds only. [Source index](OPTIMIZATION_MAP.md)
