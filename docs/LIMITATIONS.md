# Limitations

- The formal throughput covers one model, one ten-GPU system, one client and a warmed 256K prompt. Cold prefill, time to first token, concurrency and shorter prompts have different performance profiles.
- The formal workload and slot snapshot are private. The package includes scored aggregates and a separate synthetic protocol.
- Access to a byte-identical historical BF16 GGUF could not be verified. The official checkpoint route and public synthetic run have yet to be executed on a ten-card system. See [model acquisition](REPRODUCIBILITY.md).
- Operator comparisons and workload checks cover the recorded model and tasks. Whole-generation bitwise determinism and quality on modified weights or other GPU architectures remain unverified.
- The published loopback server is intended for local benchmarking. Building from pinned research sources does not establish a production security support commitment.
