# Hardware

| Item | Formal conditions |
| --- | --- |
| GPU | 10 Tesla P100, GP100 / SM 6.0 |
| Interconnect | PCIe with explicit pinned host-memory staging |
| Server | Dual socket with asymmetric 3+1 DIMM population |
| Placement | Process bound to the selected NUMA node |
| Application clocks during measurement | 715 MHz memory, 1328 MHz graphics |
| Memory | Observed peak on one GPU was 9,714 MiB |
| Runtime | One slot, layer split, FP16 K and V, context capacity 266,752 |

Choose GPU order using your PCIe topology and available VRAM. The launcher leaves clocks and NUMA binding to the operator. On Linux, `numactl --cpunodebind=NODE` is an optional prefix, with `NODE` selected for your host. CPU power management, GPU clocks, host-memory placement and competing PCIe traffic can affect observed throughput.

Set `CUDA_VISIBLE_DEVICES` to a comma-separated list of local GPU indices. The list controls the cards visible to the layer-split loader. The measured preset expects ten cards for the reported result and uses eight output shards. Fewer or differently sized cards may change fast-path eligibility or fail to fit the model. Skip UUIDs or card ordering from other hosts.

Allow VRAM for all model shards, KV and CUDA workspace, with spare capacity on each card. The 9,714 MiB historical peak is an observation for that layout. Use enough system RAM for CPU-resident tensors, pinned transfer buffers and filesystem cache. Host RAM and per-card VRAM minimums across different layouts have not been established. For disk sizing, reserve the model file, room for builds and slot data, and several hundred GB if retaining the checkpoint plus both conversion files. See the [model guide](REPRODUCIBILITY.md).

The build disables CUDA peer copies and NCCL. Cross-card transfers in this preset use host staging on both the smoke and full-context paths.
