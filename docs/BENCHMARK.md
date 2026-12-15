# Measuring decode at 262,144 tokens

[Final results](../benchmarks/results/formal-r28.json) · [All valid R28 comparisons](../benchmarks/results/r28-comparisons.csv) · [Formal milestone history](../benchmarks/results/history.csv)

## What was timed

One streaming client sent three long tasks to a single slot. The server capacity was 266,752. Each request used a restored 261,756-token prefix plus 388 recomputed tokens. All six requests in the last paired comparison had 262,144 input positions, passed retrieval and end-marker checks and stopped at natural EOS without truncation.

For token-bearing server-sent events with arrival times `t1 … tn` and token counts `c1 … cn`, the rate is `(sum(c) − c1) / (tn − t1)`. All tokens in one event share an arrival time. A rolling window of 128 tokens spans 127 intervals. The headline is the median of the three request rates. Prefill, time to first token, short probes and aggregate multi-client throughput are outside this metric.

| Task | Control tokens | Control tok/s | R28 tokens | R28 tok/s | R28 minimum over 128 | Samples at 1,328 MHz, control → R28 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Handover | 2,585 | 84.632696 | 2,830 | 85.821512 | 83.174050 | 22/60 → 38/60 |
| Capacity | 2,818 | 84.573138 | 3,132 | 85.319266 | 82.873323 | 32/70 → 48/80 |
| Drill | 3,378 | 84.797246 | 3,177 | 85.635364 | 83.160335 | 34/80 → 51/80 |

The same-session control was `byte-final` at 84.632696 tok/s. The measured gain was **1.002668 tok/s**, or **0.138346 ms/token** saved. Its earlier independent freeze measured 84.858480 tok/s. The comparison with R27 uses its historical 72.324346 tok/s, a gain of **13.311018 tok/s (18.40%)** and **2.149184 ms/token** saved.

Memory and graphics application clocks were 715 and 1,189 MHz. The new run sampled 1,328 MHz more often on every task. Boost shares were 36.67%, 45.71%, 42.50% for the control and 63.33%, 60.00%, 63.75% for the candidate. These are sampled frequencies. The published numbers include clock and output differences without correction. The 71 hardware samples over 354.701 seconds cover the paired job, including setup. The per-task clock counts above pool device observations.

## Reading the experiment data

Round 28 recorded 406 successful builds and 247 complete short comparisons. Of the long comparisons, 72 met the original conditions and three failed them. Fifteen candidates advanced. The CSV contains 432 task rows, six per valid pair. Group by `pair` and `arm`. The `candidate_promoted` field applies to the pair. `tokens` counts generated tokens and `prompt` counts the entire input. Clock samples and rolling minima refer to the individual request. Invalid runs and short rates contribute no points to the curve.

The history CSV spans 34 promotions from R24 through R28. Points are ordered by promotion, with no elapsed-time scale. Each control belongs to its own session. Differences between neighboring points can include changes in clocks and generated text. Hardware-counter and exactness observations are summarized in [SM60 notes](OPTIMIZATION.md).

## Reproduce the protocol

1. Start the full server using the [quickstart](QUICKSTART.md). Use a dedicated local slot directory.
2. In a second shell run `python3 benchmarks/scripts/synthetic_256k.py`. The [client](../benchmarks/scripts/synthetic_256k.py) constructs a fictional dossier with a known retrieval code, primes a shared prefix and saves slot 0 through `POST /slots/0?action=save`.
3. For each task the client restores that snapshot with `POST /slots/0?action=restore` and sends the entire token list to `POST /completion`. It requests streaming token IDs, prompt caching, greedy decoding, seed 141421, natural EOS and up to 4,096 generated tokens.
4. Read the JSON output for cache and evaluation counts, generated length, per-task rate, retrieval, completion and EOS. Snapshot granularity can change the cached/recomputed split. The client checks their sum and reports the observed split.

The public client exercises the method on different text. The original prompts, responses and state remain private. No public synthetic result is included in the formal score.
