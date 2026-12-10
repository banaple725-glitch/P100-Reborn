# P100-Reborn v1.0.1 — Reproducibility & Developer Experience

The historical BF16 source is available again from a pinned ggml-org archive. The model preparation tool checks its expected digest, resumes downloads, accepts local BF16 and FP16 GGUFs, and reports tensor precision and frozen-output equivalence. A separate Qwen checkpoint path can produce an alternative FP16 GGUF. [Model guide](docs/REPRODUCIBILITY.md)

The quickstart now includes tagged clone commands, environment checks and a frozen-source build option. The three README versions share the same workflow. The agent guide points to model preparation, automated release checks and the existing optimization IDs. [Quickstart](docs/QUICKSTART.md) · [Agent guide](AGENTS.md)

Formal performance is unchanged. `build-qwen4-r9-g` decoded Qwen4-35B-A3B at **50.1506 tok/s median** on ten Tesla P100s after filling 262,144 context tokens. The release adds relative SSE event timings, rolling stability and anonymized GPU memory and utilization peaks. [Benchmark evidence](docs/BENCHMARK.md) · [Hardware](docs/HARDWARE.md)

CPU-only checks validate tracked release files, checksums and links. Source replay also verifies all **4,901** reconstructed files. The original prompt and snapshots remain private. Archive availability was checked by a partial download and matched against historical metadata and tensor tables. This release did not repeat the full archive conversion or long tests. Full official-checkpoint conversion, byte equivalence on that alternative path and a ten-card synthetic benchmark remain unverified.
