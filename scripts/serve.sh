#!/usr/bin/env bash
set -euo pipefail
model=$(realpath -- "${1:?Path to complete FP16 GGUF}")
slots=$(realpath -- "${2:?Directory for slot snapshots}")
cd -- "$(dirname -- "$0")/.."
options=$(python3 -c 'import json; from pathlib import Path
for key, value in json.loads(Path("configs/example/r9-g.json").read_text()).items():
    print(f"{key}={value}")')
mapfile -t options <<< "$options"
export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1
export "${options[@]}"
export GGML_CUDA_DISABLE_GRAPHS=1
exec "${BUILD_DIR:-build}/bin/llama-server" -m "$model" --host 127.0.0.1 \
    --port "${PORT:-18096}" -c 266752 -ngl 99 -sm layer --fit off -np 1 \
    -ctk f16 -ctv f16 -fa auto --no-context-shift --cache-prompt -cram 0 \
    -lzm auto -ot '^per_layer_token_embd\.weight$=CPU' -t 12 -b 768 -ub 384 -lv 4 \
    --slot-save-path "${slots%/}/" --backend-sampling --spec-type none
