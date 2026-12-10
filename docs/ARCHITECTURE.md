# Architecture

P100-Reborn layers GP100 and Qwen4-specific changes over pinned llama.cpp. Model weights are loaded through GGUF, then assigned by layer across the visible devices. Within a layer, eligible single-token FP16 projections use GP100 GEMV kernels. The router selects experts at runtime, and specialized MoE kernels compute their activations and merge their weighted contributions. Hybrid recurrent layers and QSA attention keep the model's inference state. The last activation fans out to eight vocabulary shards, and supported sampling paths combine per-shard candidates.

Cross-device tensors travel through pinned host memory. The scheduler can submit host input early and uses events to preserve producer/consumer order, including when there is only one scheduler copy. QSA affine metadata and host-side pool bookkeeping shrink the amount of data that must traverse this path at long context. Resulting positions, expert IDs and scores are computed from the current model and prompt.

[Optimization map](OPTIMIZATION.md) · [Hardware conditions](HARDWARE.md)
