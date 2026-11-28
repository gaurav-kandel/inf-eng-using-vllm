# Module 11 — Prefill versus Decode: Two Inference Workloads

The same Transformer weights can behave like two very different GPU workloads. **Prefill** processes many prompt positions together. **Cached decode** processes one newly generated position per request while reading the keys and values accumulated so far.

That difference explains why inference systems care about weight reuse, KV-cache placement, batching, scheduling, and memory bandwidth. This chapter starts with shape and traffic calculations, then builds a small cached Transformer block and measures both phases.

> **Reference environment:** a T4 is useful for the CUDA measurements, but the notebook also runs its shape calculations and benchmark paths on CPU with smaller fallback dimensions. The block uses random weights and is an execution experiment, not a language-quality test.

## Learning objectives

By the end of this chapter, you should be able to:

- distinguish prefill work from a cached single-token decode step;
- explain why the same weight matrix has different arithmetic intensity at different row counts;
- account for KV-cache reads that remain during decode;
- distinguish TTFT, ITL, prompt throughput, and output throughput; and
- explain why continuous batching improves utilization while adding latency and memory trade-offs.

## 1. One request, two phases

Suppose a user sends a 128-token prompt and the model generates four new tokens:

![A prompt is processed once during prefill, then one token is added per decode step](assets/module-11/prefill-decode-lifecycle.svg)

- **Prefill:** one forward pass processes all 128 prompt positions, populates the KV cache, and produces the first output token.
- **Decode 1:** the first generated token is the new input; the model predicts token 2.
- **Decode 2:** token 2 becomes the new input; the model predicts token 3.
- **Decode 3:** token 3 becomes the new input; the model predicts token 4.

The first output token comes from the last-position logits of prefill. The three later output tokens require three cached decode passes.

The model architecture and weights did not change. The shape of the work presented to the hardware did.

## 2. The shape difference

Use batch size 1, hidden dimension 768, 12 attention heads, head dimension 64, and a 128-token prompt.

### Prefill

The hidden states are:

$$
X:[1,128,768].
$$

A linear layer sees 128 rows:

$$
[128,768]\times[768,768].
$$

The attention tensors are:

$$
Q,K,V:[1,12,128,64],
$$

with conceptual causal scores `[1, 12, 128, 128]`.

### Cached decode

After prefill, K and V for 128 positions are in the cache. The next step receives only one new hidden-state row:

$$
X_{\mathrm{new}}:[1,1,768].
$$

The new query has shape:

$$
Q_{\mathrm{new}}:[1,12,1,64].
$$

The keys include the 128 cached positions plus the new position:

$$
K_{\mathrm{all}}:[1,12,129,64].
$$

The score shape is `[1, 12, 1, 129]`.

| Operation | Prefill | One cached decode step |
| --- | --- | --- |
| New hidden-state rows | 128 | 1 |
| Q shape | `[1,12,128,64]` | `[1,12,1,64]` |
| K/V available | 128 positions | 129 positions |
| Attention scores | `[1,12,128,128]` | `[1,12,1,129]` |

![Prefill has many query rows; decode has one new query reading a growing KV history](assets/module-11/prefill-decode-shapes.svg)

## 3. Why prefill often uses the GPU efficiently

For a weight matrix `[768, 768]`, a dense projection costs approximately:

$$
2MKN\ \text{FLOPs}.
$$

For prefill with 128 rows:

$$
2\times128\times768\times768\approx151\ \text{million FLOPs}.
$$

For one decode row:

$$
2\times1\times768\times768\approx1.18\ \text{million FLOPs}.
$$

Prefill performs 128 times as much arithmetic for this projection. It is not necessarily 128 times slower: larger matrices expose more parallel work, reuse the weight tiles across more rows, and can use more efficient kernels.

### Work is not the same as time

The same FP16 weight matrix occupies:

$$
768\times768\times2=1{,}179{,}648\ \text{bytes}=1.125\ \text{MiB}.
$$

Ignoring activation traffic and assuming effective weight reuse:

| Workload | Weight bytes | Projection FLOPs | Weight-only FLOPs/byte |
| --- | ---: | ---: | ---: |
| One decode row | 1.125 MiB | 1.18M | approximately 1 |
| 128 prefill rows | 1.125 MiB | 151M | approximately 128 |

![More token rows reuse the same weight matrix and increase arithmetic intensity](assets/module-11/weight-reuse.svg)

This is why prefill is often relatively compute-intensive while single-request decode is often more sensitive to weight movement and fixed overhead. These are common patterns, not guarantees: short prompts, large decode batches, small models, long contexts, and kernel choices can change the balance.

## 4. Decode still reads the KV cache

KV caching saves the recomputation of earlier Q/K/V projections and hidden states. It does not eliminate the need to read historical keys and values for the new query.

For one head with head dimension 64:

| Phase | Query | Keys | Score matrix |
| --- | --- | --- | --- |
| Prefill | `[128,64]` | `[128,64]` | `[128,128]` |
| Cached decode | `[1,64]` | `[129,64]` | `[1,129]` |

![A decode query reads the prefix K/V cache and appends one new entry](assets/module-11/kv-cache-traffic.svg)

As context grows from 128 to 8,192 tokens, one new query can need to read a much longer K/V history across every layer. Long contexts and many concurrent requests therefore make KV-cache capacity and bandwidth important even though the old keys and values are not recomputed.

### Numerical KV-cache example

For a 24-layer Transformer with 8 KV heads, head dimension 64, FP16 values, 2,048 cached tokens, and batch size 1:

$$
2\times24\times8\times64\times2048\times2
=100{,}663{,}296\ \text{bytes}
\approx96\ \text{MiB}.
$$

That is one sequence and only the tensor payload. Larger batches, longer contexts, allocation overhead, and model-specific cache layouts increase the requirement. GQA, MQA, quantized KV caches, and efficient attention kernels reduce or manage this pressure in different ways.

## 5. Metrics that describe user experience

Tokens per second is not enough. Track at least:

| Metric | Meaning | Influenced by |
| --- | --- | --- |
| **TTFT** | time to first output token | queueing, tokenization, prefill, sampling, delivery |
| **ITL** | time between output tokens | repeated decode steps, KV reads, scheduling, delivery |
| **Prompt throughput** | input tokens processed per second | prefill batching and prompt lengths |
| **Output throughput** | generated tokens per second | decode batching, cache traffic, utilization |

For example:

| Metric | System A | System B |
| --- | ---: | ---: |
| TTFT | 200 ms | 500 ms |
| ITL | 50 ms | 20 ms |
| Output throughput | 200 tokens/s | 600 tokens/s |

System A may feel more responsive at the first token; System B may finish long generations faster and serve more total traffic. The better system depends on the application’s latency and throughput targets.

## 6. Why continuous batching matters

Consider a projection with weights `[4096, 4096]`.

One ready decode request presents:

$$
[1,4096]\times[4096,4096].
$$

Thirty-two ready requests can be combined as:

$$
[32,4096]\times[4096,4096].
$$

The weight matrix is not 32 times larger, but the operation has 32 times as many token rows. More requests can therefore improve weight reuse and total output throughput.

![Continuous batching combines ready decode rows while each request keeps its own cache](assets/module-11/continuous-batching.svg)

Batching does not automatically make one request’s latency lower. Each request still needs its own KV cache, and a larger batch can increase per-step latency, memory pressure, or queueing delay. The serving engine must choose which requests to execute together and when.

## 7. Practical lab — measure both phases

The companion notebook runs two experiments:

1. a projection sweep with `M = 1, 8, 32, 128, 512` rows; and
2. a small cached Transformer block that writes K/V during prefill and appends one K/V position during decode.

The code uses CUDA events when a GPU is available and CPU timers otherwise.

### Experiment 1 — measure weight reuse

```python
def benchmark(fn, warmup=8, repeats=30):
    if device.type != "cuda":
        for _ in range(min(warmup, 2)):
            fn()
        samples = []
        for _ in range(min(repeats, 5)):
            start = time.perf_counter()
            fn()
            samples.append((time.perf_counter() - start) * 1000)
        return statistics.median(samples)

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop))
    return statistics.median(samples)
```

Use a 4,096 × 4,096 FP16 weight matrix on CUDA, or a smaller CPU fallback. Record latency, rows per second, achieved TFLOP/s, and an idealized FLOPs/byte estimate. Inspect rows/sec and TFLOP/s together: a larger batch may take longer but process many more rows.

For example, if one row takes 0.10 ms and 128 rows take 0.40 ms, latency increases 4× while row throughput increases 32×. The values are illustrative; the notebook records the actual environment.

### Experiment 2 — a cached Transformer block

The educational block has three operations:

- `project_qkv`: normalize and create Q, K, and V;
- `prefill`: write all prompt K/V entries and use a causal mask; and
- `decode`: write one new K/V entry and attend over the cache.

```python
class CachedTransformerBlock(nn.Module):
    def __init__(self, d_model=768, n_heads=12, mlp_ratio=4):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, mlp_ratio * d_model)
        self.fc2 = nn.Linear(mlp_ratio * d_model, d_model)

    def project_qkv(self, x):
        batch, tokens, _ = x.shape
        q, k, v = self.qkv(self.ln1(x)).chunk(3, dim=-1)

        def split(tensor):
            return tensor.reshape(
                batch, tokens, self.n_heads, self.head_dim
            ).transpose(1, 2)

        return split(q), split(k), split(v)

    def finish(self, x, attention):
        batch, tokens, hidden = x.shape
        attention = attention.transpose(1, 2).contiguous()
        attention = attention.reshape(batch, tokens, hidden)
        x = x + self.out_proj(attention)
        mlp = self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x + mlp

    def prefill(self, x, k_cache, v_cache):
        _, tokens, _ = x.shape
        q, k, v = self.project_qkv(x)
        k_cache[:, :, :tokens, :].copy_(k)
        v_cache[:, :, :tokens, :].copy_(v)
        attention = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=0.0
        )
        return self.finish(x, attention)

    def decode(self, x_new, k_cache, v_cache, position):
        if x_new.shape[1] != 1:
            raise ValueError("decode expects one new token position")
        q, k_new, v_new = self.project_qkv(x_new)
        k_cache[:, :, position:position + 1, :].copy_(k_new)
        v_cache[:, :, position:position + 1, :].copy_(v_new)
        k_all = k_cache[:, :, :position + 1, :]
        v_all = v_cache[:, :, :position + 1, :]
        attention = F.scaled_dot_product_attention(
            q, k_all, v_all, is_causal=False, dropout_p=0.0
        )
        return self.finish(x_new, attention)
```

During prefill, `is_causal=True` masks future positions among the prompt tokens. During a single-token decode, every supplied key is in the past or is the current position, so `is_causal=False` is correct for the explicitly sliced cache. Applying a generic causal mask blindly to a non-square `[1, 129]` problem can produce an incorrectly aligned mask depending on the API.

The notebook allocates a cache, runs prefill on `[1, 128, 768]`, then decodes one `[1, 1, 768]` token at position 128. Both outputs preserve the hidden dimension.

### Benchmark limitations

The cache benchmark rewrites the same decode position for stable repeated timing. The block is much smaller than a production LLM and its weights may fit in GPU cache. It demonstrates the shape and cache-access difference; it does not prove that a multi-billion-parameter model is DRAM-bound.

## 8. Batching calculator

For a `[4096, 4096]` FP16 projection, an idealized batch arithmetic intensity can be estimated as:

$$
I(M)=\frac{2M D^2}{2(MD+D^2+MD)}
$$

where `M` is the number of decoded rows and the denominator assumes one read of weights and inputs plus one output write. With T4 reference ceilings of 65 TFLOP/s and 320 GB/s:

$$
P_{\mathrm{roof}}(M)=\min(65, I(M)\times320/1000)\ \text{TFLOP/s}.
$$

This is not a real throughput prediction. It excludes KV-cache traffic, attention, runtime overhead, and imperfect weight reuse. It does show why increasing the number of simultaneous decode rows can move a projection toward a higher arithmetic-intensity regime.

```python
def ideal_decode_roof(batch_rows, hidden=4096, peak_tflops=65.0, bandwidth_gbs=320.0):
    flops = 2 * batch_rows * hidden * hidden
    ideal_bytes = 2 * (batch_rows * hidden + hidden * hidden + batch_rows * hidden)
    intensity = flops / ideal_bytes
    roof_tflops = min(peak_tflops, intensity * bandwidth_gbs / 1000)
    return intensity, roof_tflops
```

Larger batches can improve aggregate throughput, but they consume more KV-cache memory and may increase response latency. The useful operating point is a serving decision, not a single hardware constant.

## 9. Scheduling is the systems problem

Imagine three requests arriving at different stages:

| Request | Stage | Work ready |
| --- | --- | --- |
| A | Prefill | 1,024 prompt tokens |
| B | Decode | 1 new token |
| C | Decode | 1 new token |

The scheduler must decide whether to process A’s full prefill first, prioritize B and C for ITL, or split A into chunks so prefill and decode can interleave. These choices affect TTFT, ITL, throughput, and KV-cache pressure.

![A scheduler balances prompt work, decode work, latency, and cache capacity](assets/module-11/scheduling-tradeoff.svg)

Continuous batching, chunked prefill, token budgets, and priority policies are ways of managing this trade-off. The objective is not simply to make one GEMM as fast as possible; it is to keep the system responsive and well utilized under variable requests.

## 10. Knowledge check

<details>
<summary>1. How many new token positions does a cached single-request decode pass process?</summary>

One. It attends to the prefix through the KV cache, but its new input has one position.

</details>

<details>
<summary>2. Why is a prefill GEMM often more efficient?</summary>

It processes more rows using the same weight matrix, exposing more parallel work and amortizing weight movement and launch overhead.

</details>

<details>
<summary>3. Does KV caching remove all previous-token memory accesses?</summary>

No. It removes recomputation of old projections, but the new query still reads historical keys and values.

</details>

<details>
<summary>4. Why batch multiple decode requests?</summary>

To improve GPU utilization and amortize weight traffic across more token rows, while accepting KV-memory and latency trade-offs.

</details>

## Mental model

Prefill is many rows through the model at once; cached decode is one new row per request plus reads from the growing KV history. Prefill often exposes compute parallelism. Small-batch decode often exposes memory movement and fixed overhead. Continuous batching combines many decode rows, but scheduling must balance throughput, TTFT, ITL, and cache capacity.

## References

- [NVIDIA — Mastering LLM inference optimization](https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/)
- [Hugging Face — KV cache strategies](https://huggingface.co/docs/transformers/en/kv_cache)
- [PyTorch — scaled dot-product attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
- [NVIDIA — chunked prefill and serving performance](https://developer.nvidia.com/blog/streamlining-ai-inference-performance-and-deployment-with-nvidia-tensorrt-llm-chunked-prefill/)
