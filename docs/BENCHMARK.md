# Benchmark

The formal result is the median decode rate of three long runs of `build-qwen4-r9-g`. The host ran ten Tesla P100s with full unquantized Qwen4-35B-A3B FP16 weights and FP16 KV. The runtime used no P2P, no MTP, no speculative decoding and no CUDA Graph execution. The client sent 262,144 actual prompt tokens per run. Each task reused 261,756 tokens and recomputed 388. The context capacity was 266,752 with an output cap of 4,096.

| Workload | Decoded tokens | Decode tok/s | Minimum rolling 128-token tok/s |
| --- | ---: | ---: | ---: |
| Handover | 3,042 | 49.7897 | 48.9734 |
| Capacity | 3,452 | 50.1792 | 49.3459 |
| Drill | 2,886 | 50.1506 | 49.2872 |
| Median decode rate | | **50.1506** | |

All runs retrieved the requested answer, produced the completion marker and stopped at natural EOS without truncation. For each request, divide emitted tokens after the first token-bearing SSE event by the time between the first and last token-bearing events. This excludes prefill and time to first token. The rolling minimum uses 127 inter-token intervals. [Formal metrics](../benchmarks/results/formal-r9-g.json)

![Formal decode rates, stability, stage comparison and sampled GPU memory peaks](../benchmarks/formal-evidence.svg)

[Relative SSE events](../benchmarks/results/decode-events.csv) contain token counts and elapsed seconds since the first token-bearing event of each request. [Derived evidence](../benchmarks/results/formal-evidence.json) includes event counts, total decode time, rolling 128-token minimum, maximum and population standard deviation, and sampled anonymous hardware peaks. Repeated tokens within one SSE event share its timestamp. The figure subsamples the rolling series for readability. No absolute wall-clock timestamps, generated text or prompts are included.

Round 8 and Round 9 medians use the same formal long-test protocol in separate sessions. The historical figure of about 23 tok/s has insufficient comparable evidence for this series. GPU utilization is a sampled whole-job peak. Decode-only bandwidth and mean utilization for each card were not captured.

| Quantity | What the report measures |
| --- | --- |
| Context capacity | 266,752 slots for prompt and generation with the full launcher. The smoke launcher configures 4,096. |
| Actual context | 262,144 input tokens in each scored full-context request, including reused tokens. |
| Prefill | Prompt evaluation before the first generated token, including recomputed tokens after slot restore. No prefill speed is reported. |
| Decode | Token-bearing stream interval after the first event. The score is per request with one active stream. |
| Aggregate multi-request throughput | A separate metric requiring concurrent sequences. The release reports no multi-request throughput. |

## Public synthetic workload

Run `python3 benchmarks/scripts/synthetic_256k.py` against a locally launched server. It creates a fictional observatory dossier with a known retrieval code, a common 261,756-token prefix and three synthetic task suffixes. It primes and saves one server slot, restores it for each request and checks total prompt tokens, cache reuse, retrieval, completion markers and EOS. Recurrent checkpoint granularity can change how many tokens are recomputed. The client reports actual cache and prompt evaluation counts.

The synthetic timing uses the formal SSE formula. Each request uses greedy decoding (temperature 0, seed 141421), an output cap of 4,096 tokens and natural EOS enabled. The client reports the median of the three per-request decode rates. Its text, generation lengths, state and results are independent of the original private workload. Use its pass/fail output to validate your setup. No synthetic throughput score is part of this release. The [quick smoke test](QUICKSTART.md#quick-smoke-test) uses a short prompt and reports basic generation only.
