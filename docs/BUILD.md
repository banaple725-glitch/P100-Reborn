# Build

The independent build used Linux x86-64, Ubuntu 24.04, CUDA 12.6, GCC 13, CMake 3.28, Ninja 1.11 and NVIDIA driver 535.171.04. Install Python 3.12 or later and Git for source preparation. Install CUDA with SM 6.0 support and a Pascal-compatible driver through NVIDIA's distribution channels.

On Ubuntu 24.04, install the build and deployment utilities alongside your CUDA toolkit and driver.

```bash
sudo apt-get install git python3 python3-venv python3-pip g++-13 cmake ninja-build curl numactl
```

```bash
bash scripts/build.sh --frozen
ldd -r build/bin/llama-server
```

Bash and the standard Linux coreutils are used by the entrypoints. Run `bash scripts/check-env.sh` to report toolchain, Pascal support, GPU memory, driver and storage availability. Install the matching toolchain yourself.

The build fetches and verifies source when `source/` does not exist. For an existing tree `--frozen` checks all source hashes before configuring. Normal `bash scripts/build.sh` can compile edited source without scanning it, and leaves existing source files alone. For offline replay, obtain the exact archive in [source.json](../manifests/source.json) and run `python3 scripts/fetch-source.py --archive PATH` before building.

The CUDA build targets `60-real` and `llama-server`. Peer copies, NCCL, CUDA VMM and the web UI are disabled at compile time. The launcher disables general graph capture, keeps the specialized local CUDA graphs and explicitly requests `--spec-type none`. The measured command used the default disabled speculation setting. The full command is in [serve.sh](../scripts/serve.sh).

Run the build in a clean release directory. When upgrading from an older release use a fresh checkout so its generated tree and CMake cache stay separate. [Model preparation and full launch](QUICKSTART.md)

Set `NVCC`, `CUDAHOSTCXX`, `BUILD_JOBS` and `BUILD_DIR` as needed. Use a new build directory when changing compilers. Relative build paths resolve from the release root. The hashes in [formal-build.json](../manifests/formal-build.json) identify the measured binaries. Local tools and linker settings can produce different binary hashes.

In a Git checkout with Bash available, run `python3 scripts/check-release.py` on a CPU-only machine to check file syntax, local links and checksums. Add `--replay-source` when you need to replay the patch or verify an existing pristine source tree. The default check skips the upstream download, CUDA compilation and all model work.
