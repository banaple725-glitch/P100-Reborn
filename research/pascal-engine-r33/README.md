# Pascal Engine R33 research snapshot

[简体中文](README.zh-CN.md) · [Five research topics](OPTIMIZATIONS.md) · [Measurements](BENCHMARKS.md) · [Correctness](CORRECTNESS.md) · [Limits](LIMITATIONS.md)

[R28 to R33 milestones](R28-R33.md) · [Counterexamples](NEGATIVE-RESULTS.md)

How much time does one decode step spend waiting for another device when every transfer passes through the host? The snapshot connects this question to CUDA kernels, worker submission, host page residency and the original timing records.

**The native R33 implementation is a reproducible source delta against P100-Reborn v1.1.0.** CPU recounts and selected operator references run independently. Full inference requires external model data, hardware and deployment-specific preparation.

## Start on a CPU

With Python 3.12, run this from the directory containing this file.

~~~sh
python -B scripts/recount.py
~~~

The script checks the delta and the V2 source hashes. It recomputes 115 three-task medians from 59 sessions and derives 12 rates from arrival endpoints in two paired sessions. See [Reproduce](REPRODUCE.md) for existing Python and Node.js checks. A recount tests the consistency of the retained data.

## Explore the source

1. Follow [Build](BUILD.md) to prepare the public v1.1.0 release with its pinned upstream source. Apply the 52-file delta to recover 4,976 files. A prepared base works offline. No private repository access is required for restoration.
2. Read the [architecture](ARCHITECTURE.md) and [topic guide](OPTIMIZATIONS.md). The separate V2 portfolio is `r33-portfolio-bf`. See [V2 scope](V2-SCOPE.md) and the [lab guide](lab/README.md) before reusing the examples.
3. Compare the [task records](evidence/native.json), [research history](RESEARCH-HISTORY.md) and [numerical failures](CORRECTNESS.md). This review did not compile the CUDA targets or rerun inference on a P100.

## Quoting the result

The promoted native `r33-gap-map` median was **99.502561 tok/s** over three tasks. The original Qwen4-35B-A3B ran with FP16 weights and FP16 KV on ten Tesla P100 PCIe 16 GB cards at 715/1189 MHz application clock settings. A single request decoded one token at a time using explicit CPU staging. There was no GPU P2P, NVLink transfer, MTP or speculative decoding.

Each input occupied 262,144 positions, with 261,756 restored and 388 recomputed. The client timed intervals between the first and last output arrivals. This excludes time to first token, snapshot loading and cold prefill. Only one of eleven subsequent control medians for that build in Round 33 reached 100. Its **100.248694** is a historical reference. The recorded 144/144 checkpoint hits do not establish independent full-vocabulary agreement.

[Sources and terms](THIRD-PARTY.md) · [Third-party notices](THIRD-PARTY-NOTICES.md) · [Changes](CHANGELOG.md)

This review draft grants no new license for the additions, documentation or data. Existing notices remain applicable to their respective components.
