# Reproducibility

## Source and build

The [source manifest](../manifests/source.json) fixes the official archive and ordered patch. The patch replays to **4,901** files, each with the same SHA-256 as its corresponding entry in the prior 4,902-file Round 10 release manifest. The removed entry was an uncompiled `ggml-backend.cpp.orig-r6` backup. The compiled inputs and CUDA build flags are unchanged. Round 10's independent CUDA build completed 348 steps and passed `ldd -r`. The throughput figures use the frozen lab binaries identified in [formal-build.json](../manifests/formal-build.json).

## Model acquisition

The test's `Qwen4-35B-A3B-BF16.gguf` was 111,092,612,832 bytes at ggml-org revision `139730111990ae9f6dee8c4660d15a3b7a127c95`. The original file returned HTTP 404 during packaging. If you already have a lawfully obtained copy, verify it before conversion.

| Artifact | Historical SHA-256 |
| --- | --- |
| BF16 input | `6d6bad5e4c8287cef7d90342aa75720cd4eb25ea7c6c3e8a5d906d3cec9ddcbc` |
| FP16 output | `007be04ff51020f77f3d7f375f2ecb12d703fc1ce2eca0cbfb9daa4658a32750` |

The official Qwen revision below is identified as the primary input by ggml-org's published source metadata. The pinned engine has a Qwen4-aware converter. Budget hundreds of GB for the checkpoint and both GGUF files. [Official Qwen checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/e45bb9529f2e6c3f4c2c91984926a3e1619f296d) · [ggml-org source metadata](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/blob/a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11/.src_sha)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r source/requirements/requirements-convert_hf_to_gguf.txt
pip install ./source/gguf-py huggingface_hub
mkdir -p models
hf download Qwen/Qwen4-35B-A3B \
  --revision e45bb9529f2e6c3f4c2c91984926a3e1619f296d \
  --local-dir models/qwen4-checkpoint
python source/convert_hf_to_gguf.py models/qwen4-checkpoint \
  --outtype bf16 --outfile models/Qwen4-35B-A3B-BF16.gguf
python scripts/convert_fp16.py models/Qwen4-35B-A3B-BF16.gguf \
  models/Qwen4-35B-A3B-FP16.gguf
sha256sum models/Qwen4-35B-A3B-{BF16,FP16}.gguf
```

The public-checkpoint conversion has yet to be run end to end. Converter metadata and layout may differ. Compare checksums before claiming byte identity. The release converter leaves existing FP32 tensors in their original precision, converts BF16 tensors to FP16 and fails on nonfinite values or FP16 overflow. The default conversion is the historical route. The optional `--stable` mode retains additional selected tensors in FP32 and changes the artifact.

## Workload

The original workload and snapshot remain private. The [synthetic client](BENCHMARK.md) reproduces the 256K context and measurement protocol with newly generated inputs. Expect different output and potentially different speed.
