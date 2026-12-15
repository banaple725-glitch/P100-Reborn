#!/usr/bin/env bash
set -euo pipefail
context=266752
if [[ ${1:-} == --smoke ]]; then
    context=4096
    shift
fi
if [[ $# -ne 2 ]]; then
    printf 'Usage: bash scripts/serve.sh [--smoke] MODEL.gguf SLOT_DIRECTORY\n' >&2
    exit 2
fi
if [[ ! -r $1 || ! -f $1 ]]; then
    printf 'GGUF file is missing or unreadable: %s\n' "$1" >&2
    exit 1
fi
model=$(realpath -- "$1")
mkdir -p -- "$2"
slots=$(realpath -- "$2")
cd -- "$(dirname -- "$0")/.."
server=${BUILD_DIR:-build}/bin/llama-server
if [[ ! -x $server ]]; then
    printf 'Server binary is missing: %s. Run bash scripts/build.sh first.\n' "$server" >&2
    exit 1
fi
options=$(python3 -c 'import json; from pathlib import Path
for key, value in json.loads(Path("configs/example/rank-packs.json").read_text()).items():
    print(f"{key}={value}")')
mapfile -t options <<< "$options"
export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1
export "${options[@]}"
export GGML_CUDA_DISABLE_GRAPHS=1
exec "$server" -m "$model" --host 127.0.0.1 \
    --port "${PORT:-18096}" -c "$context" -ngl 99 -sm layer --fit off -np 1 \
    -ctk f16 -ctv f16 -fa auto --no-context-shift --cache-prompt -cram 0 \
    -lzm auto -ot '^per_layer_token_embd\.weight$=CPU' -t 12 -b 768 -ub 384 -lv 4 \
    --slot-save-path "${slots%/}/" --backend-sampling --spec-type none
