# Module 16 — Hands-on LLM Inference Benchmarking

This capstone lab measures how prompt length and batch size affect local model execution on a GPU. It connects prefill, cached decoding, TTFT, TPOT, throughput, and peak memory into one reproducible experiment.

The benchmark runs a small causal language model directly through PyTorch and Transformers. It is a model execution benchmark, not a production server benchmark: it excludes network transport, independently arriving clients, queueing, and vLLM scheduling.

## Learning objectives

- separate prompt prefill from one-token-at-a-time cached decoding;
- measure local first-token latency, TPOT, end-to-end latency, and aggregate throughput;
- compare batch sizes and prompt lengths with repeated trials;
- record peak PyTorch allocated memory; and
- state what the measurements can and cannot say about a serving system.

## 1. Experiment design

We test a small matrix with fixed output length:

| Experiment factor | Values |
|---|---|
| Batch size | 1, 4, 8 sequences |
| Prompt length | 32, 128, 256 tokens |
| Generated tokens | 24 per sequence |
| Repetitions | 3 trials per configuration |
| Model | distilbert/distilgpt2 causal LM checkpoint |
| Arithmetic | FP16 on CUDA |

![The benchmark matrix crosses batch size with prompt length](assets/module-16/benchmark-matrix.svg)

The nine configurations answer two focused questions:

- At batch size 1, how does a longer prompt change local TTFT?
- At prompt length 128, how does batching change aggregate throughput, latency, and memory?

The notebook warms up each tensor shape before collecting trials. It exports raw observations and median summaries without fabricating results.

## 2. Understand the timeline

For one request with four generated tokens:

| Event | Time |
|---|---:|
| Model invocation starts | 0 ms |
| Token 1 selected | 200 ms |
| Token 2 selected | 240 ms |
| Token 3 selected | 285 ms |
| Token 4 selected | 330 ms |

These are illustrative values.

\[
\text{TTFT}=200\text{ ms}
\]

\[
\text{E2E}=330\text{ ms}
\]

\[
\text{TPOT}=\frac{330-200}{4-1}=43.33\text{ ms/token}
\]

Total output throughput includes the first-token delay:

\[
\frac{4}{0.330}=12.12\text{ tokens/sec}
\]

The decode-phase rate is approximately \(1/0.04333=23.1\) tokens/sec. Keep these denominators explicit when interpreting charts.

![Prefill produces the first token, then cached decode produces later tokens](assets/module-16/prefill-decode-timeline.svg)

## 3. The timed execution loop

The first forward pass receives the entire prompt and builds the KV cache. Each later pass receives one selected token plus the cache:

~~~python
@torch.inference_mode()
def run_once(batch_size=1, prompt_len=128, output_len=24):
    ids = build_ids(batch_size, prompt_len)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    start = time.perf_counter()

    outputs = model(input_ids=ids, use_cache=True, return_dict=True)
    next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    cache = outputs.past_key_values
    torch.cuda.synchronize()
    timestamps = [time.perf_counter()]

    for _ in range(output_len - 1):
        outputs = model(
            input_ids=next_token,
            past_key_values=cache,
            use_cache=True,
            return_dict=True,
        )
        cache = outputs.past_key_values
        next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        torch.cuda.synchronize()
        timestamps.append(time.perf_counter())
~~~

CUDA launches are asynchronous. Synchronizing at the measurement boundaries makes the host timestamps include the completed GPU work. The synchronization itself adds overhead, so these are controlled local measurements rather than production streaming timings.

## 4. Metrics and formulas

For N generated tokens and batch size B:

| Metric | Formula | Interpretation |
|---|---|---|
| Local TTFT | first selection time − start | model-level first-token delay |
| ITL | difference between selection timestamps | interval between generated tokens |
| TPOT | (E2E − TTFT) / (N − 1) | mean decode time per request token |
| E2E | final selection time − start | full measured generation duration |
| Aggregate output rate | B × N / E2E | total generated tokens per second |

The benchmark reports mean and P95 ITL for each run, then uses medians across trials for comparison. Three trials are enough to inspect the lab; they are not enough for production P95 or P99 claims.

The notebook keeps both levels of evidence: `raw` contains one row per trial, while `summary` groups by prompt length and batch size. That makes it possible to inspect variation before looking only at the median.

~~~python
summary = raw.groupby(["prompt_tokens", "batch"], as_index=False).agg(
    median_ttft_ms=("ttft_ms", "median"),
    median_tpot_ms=("tpot_ms", "median"),
    median_output_tok_s=("aggregate_output_tok_s", "median"),
    median_peak_allocated_mib=("peak_allocated_mib", "median"),
)

focus = raw[(raw.prompt_tokens == 128) & (raw.batch == 1)]
print("TTFT samples:", focus.ttft_ms.round(2).tolist())
print("Median TTFT:", round(focus.ttft_ms.median(), 2), "ms")
~~~

## 5. Run the three investigations

### A. Longer prefill

Compare prompt lengths 32, 128, and 256 at batch size 1. Longer prompts usually require more prefill work, so local TTFT tends to rise. The relationship need not be linear because kernels, attention work, and fixed overheads change with shape.

### B. Larger batch

Hold prompt length at 128 and compare batch sizes 1, 4, and 8:

\[
\text{aggregate output tok/s}
=\frac{B\times N}{T_{\text{total}}}
\]

If eight sequences each generate 24 tokens in 1.5 seconds:

\[
\frac{8\times24}{1.5}=128\text{ output tokens/sec}
\]

Batching can improve aggregate throughput by giving matrix operations more rows and reusing resident weights. It can also increase per-request latency.

### C. Memory growth

The weights remain resident. Prompt length and batch size change cache and temporary working-set pressure:

\[
M_{\text{inference}}\approx
M_{\text{weights}}+M_{\text{KV}}+M_{\text{temporary}}+M_{\text{overheads}}
\]

The notebook records max_memory_allocated() during each run. This is PyTorch live tensor memory, including the model, and does not equal total device VRAM usage. Compare it with memory_reserved() and mem_get_info() when diagnosing capacity.

![Batching can raise aggregate throughput while changing latency and memory](assets/module-16/throughput-latency-tradeoff.svg)

## 6. Read the charts carefully

The notebook produces:

- aggregate throughput versus batch size;
- local TTFT versus batch size;
- TPOT versus batch size; and
- peak allocated memory by prompt length and batch size.

Each point is a median across complete generation trials. A larger batch can improve aggregate throughput while increasing per-request TPOT. That is a scheduling trade-off, not automatically a regression.

The memory cell also reports device free memory, PyTorch allocated memory, and PyTorch reserved memory. The export cell writes `module16_raw.csv` and `module16_summary.csv` in the notebook's current working directory. These files contain measurements from your run; they are not precomputed course outputs.

## 7. Limitations

This lab uses fixed-length, synchronized batches and a small model. It does not measure request arrival, queueing, HTTP streaming, variable output lengths, vLLM's scheduler, block-based KV allocation, or server-side goodput. The model checkpoint is useful for learning the measurement loop; its results are not a substitute for benchmarking the production model and serving configuration.

For a production comparison, repeat the workload through a version-pinned server benchmark and record the client/server timing boundary, concurrency, request distribution, cache state, and hardware.

## 8. Scorecard

After running the notebook, record measured values:

| Configuration | Median TTFT | Median TPOT | Median aggregate output |
|---|---:|---:|---:|
| Batch 1, prompt 128 | — | — | — |
| Batch 4, prompt 128 | — | — | — |
| Batch 8, prompt 128 | — | — | — |

Then answer:

1. Which batch size gives the highest aggregate throughput?
2. Which batch size gives the lowest per-request latency?
3. Does a longer prompt affect TTFT, peak memory, or both?
4. Would your choice change for an interactive chatbot?

## Mental model

**Prefill pays for the prompt. Cached decode pays for each next token. Batching raises the amount of work per iteration. A useful benchmark measures both the system's total work and the user's waiting time.**

## References

- [PyTorch CUDA semantics and timing](https://docs.pytorch.org/docs/stable/notes/cuda.html)
- [PyTorch CUDA memory management](https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management)
- [Hugging Face causal language modeling](https://huggingface.co/docs/transformers/tasks/language_modeling)
