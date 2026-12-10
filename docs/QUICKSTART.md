# Quickstart

Use Linux x86-64 with the [build dependencies](BUILD.md). Copy the HTTPS clone URL from the repository's Code menu and assign it to `REPO_URL`:

```bash
git clone --branch v1.0.0 "$REPO_URL" P100-Reborn
cd P100-Reborn
bash scripts/build.sh
```

The build fetches the fixed upstream revision, applies the patch and verifies the reconstructed source when `source/` is absent. For a release ZIP, run the build from the extracted directory. Use `sha256sum -c SHA256SUMS` at the root to verify the checked-out release files.

Obtain an unquantized FP16 text GGUF using the [model guide](REPRODUCIBILITY.md). Choose local devices by index and order them for your PCIe topology:

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9
MODEL=models/Qwen4-35B-A3B-FP16.gguf
```

## Quick smoke test

Start the server with a 4,096-token context capacity and wait for its readiness log:

```bash
bash scripts/serve.sh --smoke "$MODEL" slots
```

From a second terminal in the checkout:

```bash
python3 benchmarks/scripts/smoke.py
```

The probe requests at most 32 output tokens from a short prompt and checks usable generation. Full model weights still need to fit. This probe reports no throughput score.

## Full benchmark reproduction

Stop the smoke server and restart with the default 266,752-token capacity:

```bash
bash scripts/serve.sh "$MODEL" slots
```

In the second terminal:

```bash
python3 benchmarks/scripts/synthetic_256k.py
```

The client uses a dedicated slot snapshot and 262,144 actual input tokens per measured request. It checks retrieval, a completion marker, natural EOS and the number of cached and evaluated tokens. Prefill and saving the slot may take substantially longer than decoding. See the [protocol and measurement definitions](BENCHMARK.md). Keep the slot directory local. The client reports the snapshot filename after it finishes.

## Troubleshooting

- A missing tool or binary is reported by the launcher. See [toolchain setup](BUILD.md). If your compiler changed, use a fresh `BUILD_DIR`.
- A failed source digest indicates a different archive or tree. Compare the [pinned digest](../manifests/source.json), or replay using a checked local copy. Generated source can be edited for development. Use `--verify-only` to check a pristine tree.
- For an out-of-memory startup, check free VRAM on every selected card and check the model format. The smoke context lowers KV memory use.
- A connection to another port requires both `PORT` on the launcher and `--port` on the client. If a request fails, check whether model loading has finished and inspect the local server output.
- If full-benchmark checks fail, first confirm the launcher used the full context, FP16 KV, the intended compatible GGUF and one slot. Preserve the reported cache counts alongside any measurement.
