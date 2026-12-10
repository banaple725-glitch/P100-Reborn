# Build

The independent build used Linux x86-64, Ubuntu 24.04, CUDA 12.6, GCC 13, CMake 3.28, Ninja 1.11 and NVIDIA driver 535.171.04. Install Python 3.12 or later and Git for source preparation. Install CUDA with SM 6.0 support and a Pascal-compatible driver through NVIDIA's distribution channels.

```bash
bash scripts/build.sh
ldd -r build/bin/llama-server
```

Bash and the standard Linux coreutils are used by the entrypoints. The build calls the source fetcher if `source/CMakeLists.txt` is absent. For offline replay, obtain the exact archive named in [source.json](../manifests/source.json) and run `python3 scripts/fetch-source.py --archive PATH` before building. The fetcher checks the archive and ordered patch hashes, then verifies each generated source file. Use `python3 scripts/fetch-source.py --verify-only` for a pristine existing tree.

The CUDA build targets `60-real` and `llama-server`. Peer copies, NCCL, CUDA VMM and the web UI are disabled at compile time. The launcher disables graph execution and requests `--spec-type none`.

Set `NVCC`, `CUDAHOSTCXX`, `BUILD_JOBS` and `BUILD_DIR` as needed. Use a new build directory when changing compilers. Relative build paths resolve from the release root. The hashes in [formal-build.json](../manifests/formal-build.json) identify the measured binaries. Local tools and linker settings can produce different binary hashes.
