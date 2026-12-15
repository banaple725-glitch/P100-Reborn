# Third-party components

The release patch series modifies MIT-licensed llama.cpp. The root [LICENSE](../LICENSE) preserves the upstream notice. [NOTICE](../NOTICE) records the pinned Pascal references and upstream changes. The license files here preserve those projects' attribution. The Scream-P100 notice is an upstream document describing that project's tree and paths. This archive contains no standalone Scream-P100, Strata or sFNX engine.

The source preparation script fetches the unmodified upstream archive before applying both patches. Its vendored components retain the notices in their original files.

| Component | License / notice location within fetched source |
| --- | --- |
| cpp-httplib | MIT, `vendor/cpp-httplib/LICENSE` |
| nlohmann JSON | MIT, `licenses/LICENSE-jsonhpp` and source headers |
| xxHash | BSD-2-Clause, `vendor/hash/xxhash/LICENSE` |
| SHA-256 and SHA-1 helpers | Public-domain notices under `vendor/hash/` |
| rotate-bits | MIT, `vendor/hash/rotate-bits/LICENSE.md` |
| miniaudio | Public-domain or MIT-0 terms in `vendor/miniaudio/miniaudio.h` |
| sheredom subprocess | Unlicense notice in `vendor/sheredom/subprocess.h` |
| stb_image | MIT or Unlicense terms in `vendor/stb/stb_image.h` |
| gguf-py | MIT terms from llama.cpp |

Conversion tools and dependencies are installed separately. NumPy uses BSD-3-Clause, tqdm uses MPL-2.0 and MIT terms, PyYAML uses MIT, Requests and Transformers use Apache-2.0, PyTorch uses BSD-style terms, and Hugging Face Hub uses Apache-2.0. Their distributions carry their full terms and dependency notices. NVIDIA drivers and CUDA libraries have their own terms and are obtained from NVIDIA. The Qwen4 checkpoint remains subject to its own [Apache-2.0 license](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/e45bb9529f2e6c3f4c2c91984926a3e1619f296d/LICENSE).

## Round 28 design references

Additional design references for scheduling, vector loads and memory access were the [Pascal tuning guide](https://docs.nvidia.com/cuda/pascal-tuning-guide/), [P100 patch notes](https://github.com/shinbunbun/llama-cpp-p100-patches/blob/0db87ce73fce251cd8f9411bc5be336d2414d3fc/docs/patches.md), [Marlin](https://github.com/IST-DASLab/marlin), [FlashInfer](https://github.com/flashinfer-ai/flashinfer), [FlashAttention](https://github.com/Dao-AILab/flash-attention) and [MFlashKV](https://github.com/MiniMax-AI/MFlashKV). No quantized, TMA, Tensor Core or storage-direct implementation from these projects was imported for Round 28.

The release packages the project changes as source diffs under the existing MIT terms. The above references are reading material. No separate implementation or binary from them is bundled. The pinned llama.cpp changes and Pascal attributions are recorded in [NOTICE](../NOTICE).
