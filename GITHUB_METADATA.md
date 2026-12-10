# GitHub repository metadata

| Field | Value |
| --- | --- |
| Repository name | P100-Reborn |
| Description | Unquantized Qwen4 MoE inference at 50.15 decode tok/s with a fully populated 256K context on ten Tesla P100s. |
| Topics | `tesla-p100`, `pascal`, `cuda`, `llama-cpp`, `qwen4`, `moe`, `llm-inference`, `long-context`, `fp16`, `multi-gpu` |
| Release tag | `v1.0.0` |
| Release title | P100-Reborn v1.0.0 — Tesla P100 Refuses to Die |

**Announcement**

Tesla P100 refuses to die. Ten historically $80 GPUs ran Qwen4-35B-A3B at a median 50.15 decoded tokens per second with a fully populated 256K context, unquantized FP16 weights and FP16 KV. Zero GPU P2P and zero speculative decoding. P100-Reborn packages the frozen CUDA patch, build instructions and formal benchmark data.
