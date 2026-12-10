# Third-party components

The release patch modifies MIT-licensed llama.cpp. The root [LICENSE](../LICENSE) preserves the upstream notice. [NOTICE](../NOTICE) records the pinned Pascal references and upstream changes. The license files here preserve those projects' attribution. The Scream-P100 notice is an upstream document describing that project's tree and paths. This archive contains no standalone Scream-P100, Strata or sFNX engine.

The source preparation script fetches the unmodified upstream archive before applying the patch. Its vendored components retain the notices in their original files.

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
