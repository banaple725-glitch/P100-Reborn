# Local runtime configuration

The launcher reads the frozen environment map in [rank-packs.json](rank-packs.json).
Point it at a local full-precision GGUF and a dedicated slot directory.

| Setting | Default / example |
|---|---|
| `CUDA_VISIBLE_DEVICES` | Set explicitly, for example `1,2,3,4,5,6,7,8,9,0` |
| `BUILD_DIR` | `build`, relative to the repository root, or an absolute path |
| `PORT` | `18096` on loopback |
| `NVCC` | `nvcc` on PATH, or an executable path |
| `CUDAHOSTCXX` | `g++-13` on PATH, or an executable path |
| `BUILD_JOBS` | `8` |

See [Quickstart](../../docs/QUICKSTART.md) for an end-to-end example.
