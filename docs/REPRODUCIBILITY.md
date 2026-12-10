# Reproducibility

## Source and build

`bash scripts/build.sh --frozen` prepares and verifies the fixed llama.cpp source. The release patch still replays to **4,901** files with the previously verified hashes. The independent CUDA build and dynamic-dependency checks come from Round 10. Their build inputs remain frozen. [Source manifest](../manifests/source.json) · [Build guide](BUILD.md)

## Historical model from the public archive

The former model path returned HTTP 404. ggml-org kept the original BF16 file in its public archive at the same pinned commit. The model host reports the historical 111,092,612,832 bytes and matching SHA-256, and responded to a range request during release preparation. The preparation script checks every byte of the downloaded file before use. [Pinned archive](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF-old/tree/139730111990ae9f6dee8c4660d15a3b7a127c95)

The pinned inputs and expected outputs are in [model.json](../manifests/model.json). Default preparation uses the historical conversion mode and checks that its result equals the historical FP16 digest. Run once after installing `gguf-py` as shown in the [quickstart](QUICKSTART.md).

```bash
bash scripts/prepare-model.sh
```

The script resumes the archive download in a `.gguf.part` file and checks the file's size and SHA-256. Valid completed input and output files can be reused. It reports model architecture eligibility, tensor-type counts and the output digest. A local, lawfully obtained FP16 GGUF can be inspected in place:

```bash
bash scripts/prepare-model.sh --input models/Qwen4-35B-A3B-FP16.gguf
```

You can also pass a local compatible BF16 GGUF and choose `--output`. For non-historical converted weights, the local conversion receipt ties output reuse to the verified file digest and selected mode. Keep these local receipts and all model files out of version control.

## Tensor precision

“Full FP16” here means unquantized model weights with FP16 used for converted BF16 tensors that fit, and FP16 KV in the server. The historical converter keeps native FP32 tensors in FP32. It converts BF16 tensors to FP16 where possible, rewrites an entire BF16 tensor in FP32 if any of its values exceed finite FP16 range, and rejects nonfinite source values. The optional `--stable` mode proactively keeps selected hyperconnection, SSM and per-layer convolution tensors in FP32. It produces a separate artifact. These policies predate v1.0.1.

The preserved historical BF16 and formal FP16 tensor tables match by name and shape. The formal model has **558 FP16 and 324 native FP32 tensors**. All 558 BF16 tensors converted to FP16, so the formal artifact has zero FP32 range fallbacks. Both files are 111,092,612,832 bytes. The [model manifest](../manifests/model.json) records the audit. The archive range request and historical header check reuse existing evidence. A fresh full-size download and conversion were not repeated for v1.0.1.

## Qwen checkpoint alternative

The pinned engine provides a Qwen4-aware conversion script. The public Qwen checkpoint revision is pinned for this alternative; equivalence to the archived GGUF remains unverified. Install the upstream converter requirements into the same virtual environment:

```bash
python -m pip install -r source/requirements/requirements-convert_hf_to_gguf.txt huggingface_hub
bash scripts/prepare-model.sh --download-checkpoint
```

Use `--checkpoint DIRECTORY` for a compatible local safetensors checkpoint. This path needs the pinned source, normal PyTorch converter dependencies and room for the checkpoint, a BF16 intermediate and FP16 output. The default checkpoint download route checks for about 450 GB decimal free. A complete FP16 file needs only storage for the existing file when using in-place inspection. The GGUF converter makes a conservative disk reservation to account for possible FP32 tensor fallbacks. The checkpoint route emits a separate name and reports whether SHA-256 matches the historical FP16 file. [Pinned Qwen checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/e45bb9529f2e6c3f4c2c91984926a3e1619f296d)

## Workload

The original prompts and snapshots remain private. The [public synthetic client](BENCHMARK.md) reproduces the context and measurement protocol with its own inputs. Generated outputs and throughput can vary.
