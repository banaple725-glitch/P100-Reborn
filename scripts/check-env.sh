#!/usr/bin/env bash
set -uo pipefail
missing=0
for tool in git python3 cmake ninja "${NVCC:-nvcc}" "${CUDAHOSTCXX:-g++-13}" nvidia-smi; do
    if command -v "$tool" >/dev/null; then
        printf 'Found %s\n' "$tool"
    else
        printf 'Missing %s (see docs/BUILD.md)\n' "$tool" >&2
        missing=1
    fi
done
if command -v python3 >/dev/null; then
    python3 - <<'PY' || missing=1
import importlib.util
import sys
print(f"Python {sys.version.split()[0]}; source preparation requires Python 3.12+")
modules = ["gguf", "numpy", "huggingface_hub", "torch", "transformers", "safetensors"]
print("Model preparation dependencies:", ", ".join(
    name + ("=found" if importlib.util.find_spec(name) else "=missing") for name in modules))
print("The default route uses gguf and numpy. The checkpoint route needs the converter dependencies.")
raise SystemExit(sys.version_info < (3, 12))
PY
fi
if command -v "${NVCC:-nvcc}" >/dev/null && ! "${NVCC:-nvcc}" --list-gpu-code | grep -qw sm_60; then
    printf 'CUDA Toolkit does not list sm_60. Install a Pascal-capable toolkit.\n' >&2
    missing=1
fi
if command -v nvidia-smi >/dev/null; then
    if [[ -n ${CUDA_VISIBLE_DEVICES:-} ]]; then
        devices=(-i "$CUDA_VISIBLE_DEVICES")
    else
        devices=()
    fi
    if ! nvidia-smi "${devices[@]}" --query-gpu=index,name,memory.total,memory.free,driver_version --format=csv; then
        printf 'Cannot inspect selected GPUs. Check the NVIDIA driver and device list.\n' >&2
        missing=1
    fi
fi
if [[ -r /proc/meminfo ]]; then
    grep -E '^Mem(Total|Available):' /proc/meminfo
fi
printf 'Storage available in the selected model directory or its parent:\n'
df -h -- "${1:-.}"
if ! command -v curl >/dev/null; then
    printf 'curl is needed for the default model download. Existing local model files can be used without it.\n' >&2
fi
printf 'Formal reproduction uses ten P100s. See docs/HARDWARE.md for historical capacity and clock figures.\n'
exit "$missing"
