# Quickstart

Use Linux x86-64 and install the [build prerequisites](BUILD.md). Use a Pascal-compatible CUDA Toolkit. The tested toolkit is CUDA 12.6.

```bash
git clone --branch v1.1.0 https://github.com/banaple725-glitch/P100-Reborn.git
cd P100-Reborn
bash scripts/check-env.sh
bash scripts/build.sh --frozen
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ./source/gguf-py
bash scripts/prepare-model.sh
```

The build applies both patches and checks the pinned source. Model preparation downloads and checks the historical BF16 archive and creates `models/Qwen4-35B-A3B-FP16.gguf`. A verified FP16 file at that path is reused. Plan enough space for the source file and the converter's conservative output reserve, about 334 GB decimal free for a new download. If you already have a GGUF, or need the checkpoint route, see the [model guide](REPRODUCIBILITY.md).

## Quick smoke test

Choose local GPU indices that fit the full model weights. The example uses ten devices:

```bash
export CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7,8,9,0
bash scripts/serve.sh --smoke models/Qwen4-35B-A3B-FP16.gguf slots
```

When the server is ready, run in a second terminal:

```bash
python3 benchmarks/scripts/smoke.py
```

The 4,096-token capacity is for a short generation check. This probe reports no throughput score.

## Full benchmark reproduction

Stop any smoke server with Ctrl+C. Start the full server with the default 266,752-token capacity. Use `nvidia-smi topo -m` and `numactl --hardware` to adapt the example order and CPU node to your host. Start with a clean environment without other GGML or QWEN4 overrides. The launcher reads [109 feature settings](../configs/example/rank-packs.json), uses a single slot on loopback port 18096, and leaves hardware clocks unchanged.

```bash
export CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7,8,9,0
numactl --cpunodebind=0 bash scripts/serve.sh models/Qwen4-35B-A3B-FP16.gguf slots
```

Wait for model loading to finish. In the second terminal, from the checkout root, run the public client.

```bash
python3 benchmarks/scripts/synthetic_256k.py
```

Each scored request uses 262,144 actual input tokens. The client checks retrieval, completion marker, EOS and context accounting. See the [measurement definitions](BENCHMARK.md). Keep the slot files local. Stop the foreground server with Ctrl+C when finished. The launcher installs no persistent service.

## Troubleshooting

- Use `bash scripts/check-env.sh` for toolchain, CUDA architecture, GPU memory and free-space information. The doctor reports missing model modules until you install them in your environment.
- To fetch source with a local upstream archive, use `python3 scripts/fetch-source.py --archive PATH` before building. Existing edited source is preserved. Use `--frozen` for an exact source check.
- To reuse a downloaded model, run `bash scripts/prepare-model.sh --input PATH`. An existing FP16 file is inspected in place. Partial downloads at the default path resume on the next run.
- An out-of-memory startup requires checking free VRAM and the model format. The smoke context lowers KV memory use.
- Set `PORT` on the launcher and pass the same `--port` to the client when using a different local port.
