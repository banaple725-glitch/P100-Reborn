# Hardware

| Item | Historical reference |
| --- | --- |
| CPU | 2 × Intel Xeon E5-2686 v4, 2 NUMA nodes |
| RAM | 128 GiB installed, 4 × 32 GiB DIMMs configured at 2133 MT/s |
| DIMM population | Three memory channels populated on one socket, one on the other |
| GPU | 10 × Tesla P100 PCIe 16 GB, GP100 / SM 6.0 |
| GPU interface | PCIe Gen 3 ×16 maximum capability as reported by the devices |
| Topology | All ten GPUs reported CPU affinity to the same NUMA node |
| Transfers | Explicit pinned host-memory staging, no peer access |
| Application clocks | 715 MHz memory and 1189 MHz graphics during formal measurements |
| Runtime | One slot, layer split, FP16 K/V, context capacity 266,752 |
| CPU-resident tensor | `per_layer_token_embd.weight`, 40,960,917,504 bytes in FP16 (about 38.15 GiB). This is tensor storage size, independent of peak CPU RSS. |
| GPU memory | Sampled per-card peaks span 13,866–14,922 MiB across the paired job. Peak GPU temperature was 43 °C. See [formal results](../benchmarks/results/formal-r28.json). |

The abstract diagram groups GPUs by CPU affinity. It omits switch paths and exact negotiated link speeds during decode, which were not captured in the formal run.

```mermaid
flowchart LR
    A["Socket A / NUMA A<br/>3 × 32 GiB"] --- B["Socket B / NUMA B<br/>1 × 32 GiB"]
    A --- H["Pinned host buffers"]
    H --- P["PCIe fan-out<br/>10 × P100 PCIe 16 GB"]
```

Set `CUDA_VISIBLE_DEVICES` to local device indices in your preferred order. The measured preset uses ten visible cards, eight output shards and host staging in both smoke and full-context runs. Fewer cards or a different order can change fast-path eligibility or cause out-of-memory errors. Allow VRAM for weights, KV and CUDA workspace on every selected GPU. Allocate system RAM for the CPU-resident tensor, pinned buffers and the filesystem cache. No general minimum RAM or VRAM was established across other layouts.

The observed core also boosted to 1,328 MHz. The launcher leaves clocks and process placement to the operator. On Linux, `numactl --cpunodebind=NODE` can place the process on the local GPU-affine node. Balanced memory channels and faster host traffic could improve throughput. Their impact has not been measured. [Benchmark evidence](BENCHMARK.md) · [Model and disk requirements](REPRODUCIBILITY.md)
