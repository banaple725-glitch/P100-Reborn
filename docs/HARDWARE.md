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
