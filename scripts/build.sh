#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --frozen ) ]]; then
    printf 'Usage: bash scripts/build.sh [--frozen]\n' >&2
    exit 2
fi
cuda_compiler=${NVCC:-nvcc}
host_compiler=${CUDAHOSTCXX:-g++-13}
build_dir=${BUILD_DIR:-build}
for tool in cmake ninja "$cuda_compiler" "$host_compiler"; do
    if ! command -v "$tool" >/dev/null; then
        printf 'Missing build tool: %s. See docs/BUILD.md.\n' "$tool" >&2
        exit 1
    fi
done
if [[ ! -e source ]]; then
    python3 scripts/fetch-source.py
elif [[ ${1:-} == --frozen ]]; then
    python3 scripts/fetch-source.py --verify-only
elif [[ ! -f source/CMakeLists.txt ]]; then
    printf 'Existing source/ has no CMakeLists.txt. See docs/BUILD.md.\n' >&2
    exit 1
fi
cmake -S source -B "$build_dir" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=60-real \
    -DCMAKE_CUDA_COMPILER="$(command -v "$cuda_compiler")" \
    -DCMAKE_CUDA_HOST_COMPILER="$(command -v "$host_compiler")" \
    -DGGML_CUDA=ON -DGGML_CUDA_NCCL=OFF -DGGML_CUDA_NO_PEER_COPY=ON \
    -DGGML_CUDA_NO_VMM=ON -DGGML_CUDA_GRAPHS=ON \
    -DLLAMA_BUILD_COMMIT=72a780e -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF \
    -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF
cmake --build "$build_dir" --parallel "${BUILD_JOBS:-8}" --target llama-server
