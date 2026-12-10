# GitHub repository metadata

| Field | Value |
| --- | --- |
| Repository name | P100-Reborn |
| Visibility | Public |
| Default branch | `main` |
| Description | Deep MoE inference optimization for NVIDIA Tesla P100. 50.15 tok/s on Qwen4-35B-A3B with full FP16 weights and KV cache, real 256K context, no P2P, and no speculative decoding. |
| Topics | `tesla-p100`, `pascal`, `cuda`, `moe`, `llm-inference`, `inference-optimization`, `fp16`, `multi-gpu`, `long-context`, `affordable-ai`, `legacy-gpu` |
| Release tag | `v1.0.1` |
| Release title | P100-Reborn v1.0.1 — Reproducibility & Developer Experience |

**Announcement**

Tesla P100 refuses to die. Ten historically $80 GPUs ran Qwen4-35B-A3B at a median 50.15 decoded tokens per second with a fully populated 256K context, unquantized FP16 weights and FP16 KV. Zero GPU P2P and zero speculative decoding. P100-Reborn packages the frozen CUDA patch, build instructions and formal benchmark data.
