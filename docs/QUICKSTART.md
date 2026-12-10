# Quickstart

From the release root on Linux with a Pascal-compatible NVIDIA driver and CUDA Toolkit 12.6:

```bash
sha256sum -c SHA256SUMS
python3 scripts/fetch-source.py
bash scripts/build.sh
```

Obtain the full unquantized FP16 text GGUF using the [model instructions](REPRODUCIBILITY.md). Start one local slot:

```bash
mkdir -p slots
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9
bash scripts/serve.sh models/Qwen4-35B-A3B-FP16.gguf slots
```

From a second shell, when the server is ready:

```bash
curl --fail --silent http://127.0.0.1:18096/health
curl --fail --silent http://127.0.0.1:18096/completion \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Write a greeting.","n_predict":32}'
python3 benchmarks/scripts/synthetic_256k.py
```

Use a dedicated slot directory for the synthetic test. Prefill and snapshot creation can take substantially longer than decoding. The client reports its snapshot filename on completion. Set `PORT` for the launcher and pass the same `--port` to the client if you change the default.
