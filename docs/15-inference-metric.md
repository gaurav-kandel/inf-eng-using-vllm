# Module 15 — LLM Inference Metrics: TTFT, ITL, Latency, and Throughput

When someone asks whether an LLM serving system is fast, one number is not enough. A server can produce many tokens per second while making every user wait too long for the first token. Another can start immediately but deliver later tokens slowly.

This chapter builds a vocabulary for those trade-offs and measures a small causal language model locally. The local experiment explains model execution; it does not replace a networked serving benchmark.

## Learning goals

- Calculate TTFT, ITL, TPOT, end-to-end latency, and throughput.
- Explain why aggregate throughput and per-request responsiveness can move in opposite directions.
- Read P50, P95, and P99 without over-interpreting a tiny sample.
- Define goodput from an SLO and a measured work denominator.
- Run a CPU-safe local benchmark and understand what it does not measure.
- Choose the right metrics for a production vLLM dashboard.

## 1. Follow one request from start to finish

Suppose a user asks, “Explain how attention works,” and the model streams four output tokens. Use these illustrative timestamps:

![A request timeline from submission to the fourth output token](assets/module-15/request-timeline.svg)

*The timeline is schematic. The gaps are labeled with their measured meaning, while the drawing is not intended to be to scale.*

| Event | Timestamp |
| --- | ---: |
| Request sent | 0 ms |
| First token received | 400 ms |
| Second token received | 450 ms |
| Third token received | 500 ms |
| Fourth token received | 575 ms |

## 2. TTFT — time to first token

TTFT is the time a user waits before the first streamed output arrives:

$$
\mathrm{TTFT}=t_{\mathrm{first\ output}}-t_{\mathrm{request\ start}}.
$$

For the example, $400-0=\boxed{400\ \mathrm{ms}}$. Depending on where the clock starts and stops, TTFT can include request transport, queueing, tokenization, prompt preparation, GPU prefill, first-token sampling, and delivery. A client benchmark and a server trace need explicit measurement points before their numbers can be compared.

Pause and predict: if the model later emits tokens quickly but TTFT is three seconds, will the application feel responsive? Usually no. Users experience the initial silence before they experience the decode rate.

## 3. ITL and TPOT — the decode phase

Inter-token latency (ITL) is the gap between consecutive streamed outputs:

| Gap | Calculation | ITL |
| --- | ---: | ---: |
| Token 1 → token 2 | 450 − 400 | 50 ms |
| Token 2 → token 3 | 500 − 450 | 50 ms |
| Token 3 → token 4 | 575 − 500 | 75 ms |

There are four output tokens but only three intervals, so the mean ITL is:

$$
\overline{\mathrm{ITL}}=\frac{50+50+75}{3}=\boxed{58.33\ \mathrm{ms}}.
$$

Time per output token (TPOT) is a per-request quantity. For a request with at least two output tokens:

$$
\mathrm{TPOT}=\frac{T_{\mathrm{E2E}}-\mathrm{TTFT}}{N_{\mathrm{output}}-1}.
$$

With one token per streamed event, a request’s TPOT and mean ITL are usually similar. They are not interchangeable definitions. A streamed event can contain multiple tokens, especially with speculative decoding. ITL measures gaps between streamed events; TPOT amortizes post-first-token time over all output tokens except the first. See the [vLLM benchmark documentation](https://docs.vllm.ai/en/latest/benchmarking/cli/) for the current definitions.

## 4. End-to-end latency

End-to-end latency is the time until the final output event:

$$
T_{\mathrm{E2E}}=t_{\mathrm{last\ output}}-t_{\mathrm{request\ start}}.
$$

For the example, $T_{\mathrm{E2E}}=575\ \mathrm{ms}$. With one token per event:

$$
T_{\mathrm{E2E}}=\mathrm{TTFT}+\sum_{i=2}^{N}\mathrm{ITL}_i
=400+50+50+75=575\ \mathrm{ms}.
$$

The equation shows why both prompt-side delay and decode-side pacing matter. A short answer may be dominated by TTFT; a long answer gives the decode intervals more influence.

## 5. A small latency calculator

For a constant ITL approximation:

$$
T_{\mathrm{E2E}}=\mathrm{TTFT}+(N-1)\times\mathrm{ITL}.
$$

With TTFT = 400 ms, ITL = 50 ms, and 40 output tokens, the result is $400+39\times50=2{,}350\ \mathrm{ms}=2.35\ \mathrm{s}$. The steady-state decode rate is $1/0.05=20$ tokens/s. This is not the total request rate and does not include the first-token wait. The first-token portion is $400/2350\approx17.0\%$.

![The latency equation separates first-token wait from repeated decode intervals](assets/module-15/latency-decomposition.svg)

*Pause and predict: as output length grows, which term becomes more important? The repeated ITL term grows with $N-1$, while TTFT is paid once.*

## 6. Throughput: the server’s perspective

Throughput measures completed work over a benchmark interval.

### Request throughput

$$
\mathrm{requests/s}=\frac{\mathrm{completed\ requests}}{\mathrm{benchmark\ duration}}.
$$

If 100 requests complete in 20 seconds, request throughput is $5$ requests/s.

### Output-token throughput

$$
\mathrm{output\ tokens/s}=\frac{\mathrm{total\ generated\ tokens}}{\mathrm{benchmark\ duration}}.
$$

If those requests generate 8,000 output tokens, aggregate output throughput is $8{,}000/20=400$ tokens/s. That is work completed by the server, not the token rate observed by one user. If eight users each receive about 25 tokens/s, aggregate output throughput can be approximately $8\times25=200$ tokens/s while each user experiences 25 tokens/s.

![Per-user token pacing and aggregate server throughput are different views of the same workload](assets/module-15/throughput-views.svg)

## 7. Why batching can trade latency for throughput

Consider this illustrative steady-state decode calculation:

| Metric | Batch 1 | Batch 16 |
| --- | ---: | ---: |
| Decode step time | 20 ms | 60 ms |
| Tokens produced per step | 1 | 16 |
| Aggregate output throughput | $1/0.020=50$ tok/s | $16/0.060\approx267$ tok/s |
| Approximate per-user output rate | 50 tok/s | $1/0.060\approx16.7$ tok/s |

The batch-16 case does more total work per decode step, so aggregate throughput is higher. Each sequence receives one token every 60 ms, so its pacing is slower. These are arithmetic examples, not measured T4 results.

![A larger batch can raise aggregate work while lengthening each user’s token interval](assets/module-15/batching-tradeoff.svg)

An interactive assistant may protect TTFT and TPOT; an offline generation service may prioritize total output tokens/s. A production system measures both sides of the trade-off.

## 8. Percentiles and tail latency

Means hide outliers. Percentiles show the latency threshold experienced by a chosen fraction of observations:

| Percentile | Interpretation |
| --- | --- |
| P50 | Median; about half of observations are at or below it |
| P90 | About 90% are at or below it |
| P95 | About 95% are at or below it |
| P99 | About 99% are at or below it |

For the sorted sample $[100,110,120,130,140,150,160,170,180,1000]$ ms, the conventional even-sample median is $(140+150)/2=145$ ms. The 1,000 ms outlier remains important. Ten samples are too few for a stable P99; use a larger representative workload.

![The same service can have similar typical latency and very different tail behavior](assets/module-15/tail-latency.svg)

Service A might have mean TTFT 200 ms and P99 TTFT 1,500 ms, while Service B has mean TTFT 180 ms and P99 TTFT 450 ms. Service B is slightly faster on average and much more consistent.

## 9. Goodput: throughput that meets an SLO

Goodput adds a quality condition to throughput. First define the SLO, then count useful work produced by requests that satisfy it.

Suppose the target is TTFT ≤ 500 ms and TPOT ≤ 80 ms:

| Request | Output tokens | TTFT | TPOT | SLO result |
| --- | ---: | ---: | ---: | --- |
| A | 40 | 220 ms | 40 ms | Meets |
| B | 30 | 430 ms | 65 ms | Meets |
| C | 25 | 720 ms | 35 ms | Misses |
| D | 35 | 300 ms | 110 ms | Misses |
| E | 20 | 480 ms | 75 ms | Meets |

Three of five requests meet the SLO. Their compliant output work is $40+30+20=90$ tokens, while the run produces 150 tokens, so the compliant share is 60%. That share is not goodput yet. If the run lasted 2.0 seconds, SLO-qualified goodput would be $90/2=45$ compliant output tokens/s.

![Goodput filters completed work through latency objectives before dividing by time](assets/module-15/goodput-filter.svg)

The numerator and denominator must be explicit. Systems may define goodput in terms of requests, tokens, or application-specific work units; document the choice with the result.

## 10. Hands-on lab: local model timing

The companion notebook measures a small causal language model with an explicit greedy decoding loop. It records a local approximation of TTFT, subsequent token intervals, E2E latency, TPOT, and aggregate output tokens/s as batch size changes.

This is a model-execution benchmark. It does not include network transport, server queueing, HTTP streaming, client detokenization, or independent asynchronous arrivals. Those belong in a serving benchmark.

Install dependencies if needed:

```bash
%pip install -q "transformers>=4.57,<5" pandas matplotlib
```

The notebook chooses CUDA when available and otherwise runs a smaller CPU-safe configuration. On a T4 it uses FP16; on CPU it uses FP32. The explicit loop synchronizes at timing boundaries because CUDA launches are asynchronous relative to Python. Synchronization makes the timing interpretable but adds overhead that a production engine may avoid.

The complete implementation is in [`notebooks/15-inference-metric.ipynb`](../notebooks/15-inference-metric.ipynb). Its measurement function returns:

```python
{
    "ttft_ms": ...,          # first model output boundary
    "token_intervals_ms": [...],
    "e2e_ms": ...,           # from start through final output
    "tpot_ms": ...,          # (E2E - TTFT) / (N - 1)
    "output_tok_s": ...,     # batch_size * output_tokens / E2E
}
```

The notebook plots token intervals so you can see that a real run is not perfectly constant. GPU execution variability, Python dispatch, kernel selection, cache growth, and OS scheduling all contribute.

### Batched concurrency experiment

The notebook tests batch sizes $\{1,2,4,8,16\}$ with a common 128-token prompt and 20 generated tokens, after a warm-up at each shape. It summarizes mean TTFT, median E2E latency, mean TPOT, and aggregate output tokens/s.

Interpret the result carefully: batching several identical sequences in one forward loop approximates concurrent model work. It does not simulate independent arrivals, mixed prompt lengths, mixed output lengths, queueing, or a scheduler choosing work at each iteration.

![The local experiment connects timestamps, summary metrics, and the production boundary](assets/module-15/measurement-boundary.svg)

## 11. Production serving benchmarks

A realistic serving benchmark defines arrivals, prompt and output distributions, concurrency or arrival rate, and the measurement boundary.

### Closed-loop concurrency

Keep a fixed number of outstanding requests, such as 1, 4, 8, 16, or 32. Start a replacement when one finishes. This maps latency and throughput as concurrency rises.

### Open-loop arrival rate

Send requests at a target rate, such as 2, 5, 10, or 20 requests/s, regardless of whether earlier requests have completed. This exposes queue buildup and overload behavior.

For current vLLM serving benchmarks, the [benchmarking guide](https://docs.vllm.ai/en/latest/benchmarking/cli/) recommends GuideLLM for production server benchmarking and documents `vllm bench serve` for feature evaluation and regression testing. `vllm bench serve` measures at the benchmark client: TTFT is request send to first streamed output, ITL is the gap between streamed outputs, and TPOT is calculated once per request. Prefix-cache reuse can inflate repeated measurements, so control the seed and cache state when reproducibility requires it.

```bash
pip install "vllm[bench]"

vllm bench serve \
  --backend openai \
  --endpoint /v1/completions \
  --model your-served-model \
  --dataset-name random \
  --random-input-len 256 \
  --random-output-len 128 \
  --num-prompts 100
```

The exact options vary by vLLM release. Pin the vLLM version, record server flags, and keep the dataset seed and cache state with each result. When server-side queue time and TTFT are needed, the current documentation describes starting the server with `--enable-per-request-metrics` and saving per-request results.

## 12. Dashboard metrics

| Metric | Why it matters |
| --- | --- |
| TTFT P50 / P95 / P99 | Initial responsiveness and queueing tails |
| TPOT P50 / P95 / P99 | Per-request decode pacing |
| ITL P95 / P99 | Gaps or stalls between streamed outputs |
| E2E P50 / P99 | Time until completion |
| Requests/s | Request-serving capacity |
| Input tokens/s | Prompt-processing work |
| Output tokens/s | Decode work completed |
| Active and waiting requests | Concurrency and queue pressure |
| KV-cache utilization | Memory pressure and capacity headroom |
| Goodput | Work that meets the application SLO |

Embedding services need a different dashboard because they usually produce one result per forward pass. Focus on request latency, vectors/s, throughput, batch size, GPU utilization, and model memory rather than token-stream metrics.

## 13. Knowledge check

1. A request starts at 0 ms and its first output arrives at 300 ms. What is TTFT? **300 ms.**
2. A request produces 10 output tokens. How many consecutive-token intervals are there? **9.**
3. Can aggregate tokens/s rise while each user’s token intervals become longer? **Yes.**
4. A server delivers 600 output tokens/s, but many requests miss the TTFT SLO. Which metric captures the qualified work? **Goodput.**

## Mental model

TTFT is the first visible response. ITL describes gaps between streamed outputs. TPOT summarizes post-first-token time per output token for one request. E2E includes the whole request. Throughput counts work completed by the server. Percentiles expose the tail, and goodput asks how much completed work met the user-facing objective.

Do not optimize tokens/s in isolation. Optimize throughput subject to acceptable TTFT, TPOT, tail latency, and memory constraints.

## References

- [vLLM benchmark CLI and metric definitions](https://docs.vllm.ai/en/latest/benchmarking/cli/)
- [vLLM `bench serve` options](https://docs.vllm.ai/en/latest/cli/bench/serve/)
- [vLLM production metrics](https://docs.vllm.ai/en/latest/design/metrics/)
