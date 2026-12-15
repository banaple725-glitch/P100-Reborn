# One decode step on ten PCIe P100s

The server runs one sequence with a layer split. A layer's **owner** holds its primary weights and combines the results. A **helper** uses its own local weights and exchanges activations through the host. These roles vary by operation. The [runtime preset](../configs/example/rank-packs.json) selects the measured paths.

```mermaid
flowchart TD
    T[Current token and position] --> H[Hyperconnection and layer input]
    H --> G[30 gated delta layers]
    H --> Q[10 sparse attention layers]
    G --> R[Router and shared expert]
    Q --> R
    R --> O[Owner expert work]
    R --> P[Pinned CPU pages]
    P --> A[Three helper partitions]
    A --> B[Mapped CPU result slots]
    B --> J[Merge by original rank]
    O --> J
    J --> N[Residual and normalization]
    N -->|Next layer| H
    N -->|After layer 40| V[Eight vocabulary shards]
    V --> C[Host vote and sampling]
    C -->|Next token| T
```

## Moving data without peer access

The producer publishes the current activation into a pinned host buffer or a mapped host page. An event orders the write before a helper reads the page or copies it into local memory. Helpers return disjoint results through host storage. A consumer waits for the event associated with its own range. Reusable plans bind address, shape, stream and event ownership. Activation values, routes and active lengths change at every step.

**Gated DeltaNet (GDN).** The owner projects the first 5,120 QKV rows. Two helpers handle the remaining 3,072 V rows and 4,096 Z rows. Separate return streams let the owner use V without waiting for every Z result. History and recurrent state remain on the owner.

**Sparse attention (QSA).** The auxiliary projection sends 5,120 QKV rows before 4,096 gate rows. Queries and keys share a rotary launch. For eligible layouts the launch also publishes the FP16 cache update and selection metadata. The live mask bounds the work while the allocation stays stable. The indexer scores current keys and resolves the exact rank boundary before sparse attention.

**Mixture of experts.** Each of 40 layers selects eight of 256 experts using current FP32 logits. Helpers cover contiguous groups of 86, 85 and 85 expert IDs. The owner retains the complete matrices and takes remaining routes. The CPU result slots preserve the winning ranks. The owner combines terms in their original order and includes the shared expert.

**Output.** Eight shards cover all 248,320 vocabulary rows. The host collects the local results and advances the sampler. No extra token is proposed or verified.

## Executor V2 coverage

Fixed copy plans, event management, partition routing, shared expert projections, local graph replay and selected resident kernels ran on the measured path. Diagnostics observed both GDN return plans in all 30 layers and all three helper plans in each of the 40 expert layers. General graph capture is disabled. Specialized single-device CUDA graphs are active.

The host still drives the main GGML graph, launches top-level kernels and local graphs, manages cross-device dependencies, combines votes and controls the next token. There is no cross-device parent graph. The original executor remains in use. Compiled experimental branches do not establish runtime coverage. [Source index](OPTIMIZATION_MAP.md) · [Limits](LIMITATIONS.md)
