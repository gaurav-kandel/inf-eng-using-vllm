# Module 12 — KV Cache: Shapes, Storage, and Memory Management

The key-value cache is one of the most important data structures in autoregressive inference. It prevents the model from recomputing attention keys and values for every previous token, but it also creates a per-request memory cost that grows with context length and concurrency.

This chapter develops the cache from first principles, compares MHA, GQA, and MQA storage, inspects a real Qwen2.5 cache, and connects logical tensor bytes to dynamic, static, and paged allocation strategies.

> **Reference environment:** one NVIDIA T4 is useful for the real-model experiment. The calculators run without a GPU. Downloading Qwen2.5-0.5B-Instruct requires network access.

## Learning objectives

By the end of this chapter, you should be able to:

- explain why incremental decoding caches K and V but not earlier Q tensors;
- derive KV-cache tensor shapes and storage for any decoder-only Transformer;
- calculate how sequence length, concurrency, precision, and KV-head count affect memory;
- compare MHA, GQA, and MQA cache requirements;
- inspect a real Hugging Face cache and verify its bytes against the formula; and
- distinguish logical cache storage from allocator reservation and paged block assignment.

## 1. Why cache keys and values?

Suppose the prompt is:

> The red shoes are

After prefill, the model selects a continuation token such as ` comfortable`. The next decode step receives only that new token. Without a cache, an implementation could recompute attention projections for the entire growing prefix on every step.

![Without caching the prefix is recomputed; with caching only one new K/V pair is appended](assets/module-12/kv-cache-reuse.svg)

For causal self-attention:

$$
\operatorname{Attention}(Q,K,V)=
\operatorname{softmax}\left(\frac{QK^\mathsf{T}}{\sqrt{d}}+\text{mask}\right)V.
$$

During incremental decode:

1. calculate the new token’s Q, K, and V;
2. append its K and V to each layer’s cache;
3. use the new Q to attend over all cached K and V; and
4. discard the new Q after the current attention output is computed.

Earlier queries are not needed again: each old Q already produced the representation for its own position. Earlier K and V remain useful because every later query may attend to them.

KV caching saves recomputation. It does **not** remove historical attention or the memory traffic needed to read previous K/V entries.

## 2. Cache tensor shapes

Use a GPT-2-style example:

| Symbol | Value | Meaning |
| --- | ---: | --- |
| `B` | 1 | batch size |
| `L` | 6 | Transformer layers |
| `H_KV` | 12 | KV heads |
| `D_head` | 64 | features per KV head |
| `T` | 128 | cached positions |
| dtype | FP16 | 2 bytes per element |

For one layer, a conventional cache layout is:

$$
K_{\mathrm{cache}},V_{\mathrm{cache}}:
[B,H_{KV},T,D_{\mathrm{head}}]
=[1,12,128,64].
$$

The new token contributes:

$$
K_{\mathrm{new}},V_{\mathrm{new}}:[1,12,1,64].
$$

After appending it, the sequence dimension grows:

$$
[1,12,128,64]\longrightarrow[1,12,129,64].
$$

![A decode step appends one token position to every layer's K and V cache](assets/module-12/cache-shape-growth.svg)

Production engines may use different physical layouts, blocking, vectorization, or sharding. The logical dimensions still describe what must be represented.

## 3. Derive the storage formula

The ideal tensor payload is:

$$
\boxed{
M_{KV}=2\times L\times B\times T\times H_{KV}\times D_{\mathrm{head}}\times b
}
$$

where:

| Term | Meaning |
| --- | --- |
| `2` | one Key tensor plus one Value tensor |
| `L` | layer count |
| `B` | active sequences represented by the batch calculation |
| `T` | cached tokens per sequence when lengths are equal |
| `H_KV` | key/value heads |
| `D_head` | dimensions per KV head |
| `b` | bytes per cached element |

For the 6-layer, 128-token example:

$$
2\times6\times1\times128\times12\times64\times2
=2{,}359{,}296\ \text{bytes}
=2.25\ \text{MiB}.
$$

For one layer, one K tensor contains:

$$
1\times12\times128\times64=98{,}304\ \text{elements}.
$$

At two bytes each, K uses 192 KiB. V uses another 192 KiB, so K+V uses 384 KiB per layer and 2.25 MiB across six layers.

### Per-token storage

Remove `B × T` from the formula to get bytes added per cached token per request:

$$
m_{\mathrm{token}}=2\times L\times H_{KV}\times D_{\mathrm{head}}\times b.
$$

This number is useful for capacity planning because total logical storage is proportional to the **sum of cached tokens across active requests**, not merely request count multiplied by a maximum context.

## 4. Context length and concurrency

Consider an illustrative model with 32 layers, 32 KV heads, head dimension 128, and FP16 cache values.

Each cached token uses:

$$
2\times32\times32\times128\times2
=524{,}288\ \text{bytes}=512\ \text{KiB}.
$$

| Cached tokens | One request | Eight equal-length requests |
| ---: | ---: | ---: |
| 512 | 256 MiB | 2 GiB |
| 2,048 | 1 GiB | 8 GiB |
| 4,096 | 2 GiB | 16 GiB |
| 8,192 | 4 GiB | 32 GiB |

![KV-cache memory grows linearly with cached tokens and active sequences](assets/module-12/cache-memory-growth.svg)

A model’s weights can fit on a 16 GB GPU while additional requests still cause an out-of-memory condition. Weights are mostly fixed after loading; KV cache grows with live request state.

For variable lengths, calculate:

$$
M_{KV}=m_{\mathrm{token}}\times\sum_{r=1}^{R}T_r.
$$

A request with 100 cached tokens and one with 4,000 do not require equal logical cache storage.

## 5. MHA, GQA, and MQA

Query-head count and KV-head count need not be equal.

![MHA uses one KV head per query head; GQA and MQA share KV heads](assets/module-12/mha-gqa-mqa.svg)

For 16 query heads:

| Attention family | Query heads | KV heads | KV storage relative to 16-head MHA |
| --- | ---: | ---: | ---: |
| MHA | 16 | 16 | 100% |
| GQA | 16 | 4 | 25% |
| MQA | 16 | 1 | 6.25% |

- **MHA:** each query head has a corresponding K/V head.
- **GQA:** groups of query heads share K/V heads.
- **MQA:** all query heads share one K/V head.

Holding layers, sequence length, head dimension, batch, and precision fixed, reducing `H_KV` reduces cache storage in direct proportion. Four-head GQA needs one-quarter of the K/V payload of 16-head MHA; MQA needs one-sixteenth.

This does not imply that the whole model becomes 4× or 16× faster, or that model quality is unchanged. It isolates one memory component.

## 6. A reusable calculator

The companion notebook starts with a pure arithmetic function:

```python
def kv_cache_bytes(
    layers,
    batch_size,
    cached_tokens,
    kv_heads,
    head_dim,
    bytes_per_value,
):
    return (
        2
        * layers
        * batch_size
        * cached_tokens
        * kv_heads
        * head_dim
        * bytes_per_value
    )
```

Use actual model configuration values rather than inferring KV-head count from query heads. For unequal request lengths, call the function with the sum of cached tokens and `batch_size=1`, or calculate each request separately and add the results.

One-byte cache formats can halve the ideal tensor payload compared with FP16, but supported kernels, scales, metadata, accuracy, and backend behavior still matter.

## 7. Practical lab — inspect Qwen2.5-0.5B-Instruct

The official model configuration reports:

| Property | Value |
| --- | ---: |
| Hidden size | 896 |
| Transformer layers | 24 |
| Query heads | 14 |
| KV heads | 2 |
| Head dimension | 64 |
| Vocabulary size | 151,936 |

Fourteen query heads share two KV heads, so each KV head serves seven query heads. This is GQA.

Install the real-model dependencies in an environment with network access:

```bash
pip install "transformers>=4.57,<6" accelerate safetensors
```

### Experiment 1 — load and inspect the configuration

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.float16 if device.type == "cuda" else torch.float32
model_name = "Qwen/Qwen2.5-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    dtype=dtype,
).to(device).eval()

cfg = model.config
head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
print("Layers:", cfg.num_hidden_layers)
print("Hidden size:", cfg.hidden_size)
print("Query heads:", cfg.num_attention_heads)
print("KV heads:", cfg.num_key_value_heads)
print("Head dimension:", head_dim)
```

The published checkpoint metadata uses BF16, but a T4 does not have native BF16 Tensor Core support. This lab selects FP16 on CUDA and FP32 on CPU.

### Experiment 2 — prefill exactly 128 tokens

Construct an exact token count by repeating a short tokenized seed:

```python
seed = tokenizer(
    "Explain why GPU memory matters for LLM inference.",
    return_tensors="pt",
)["input_ids"]
token_count = 128
repeat_count = (token_count + seed.shape[1] - 1) // seed.shape[1]
input_ids = seed.repeat(1, repeat_count)[:, :token_count].to(device)

with torch.inference_mode():
    outputs = model(
        input_ids=input_ids,
        use_cache=True,
        return_dict=True,
    )

cache = outputs.past_key_values
print("Input IDs:", tuple(input_ids.shape))
print("Logits:", tuple(outputs.logits.shape))
print("Cache type:", type(cache).__name__)
print("Cached positions:", cache.get_seq_length())
```

Current Hugging Face cache objects expose per-layer K and V states. The notebook includes a helper that also handles older `key_cache`/`value_cache` or legacy tuple forms.

For a current layered cache:

```python
def layer_kv(cache, layer_index):
    if hasattr(cache, "layers"):
        layer = cache.layers[layer_index]
        return layer.keys, layer.values
    if hasattr(cache, "key_cache"):
        return cache.key_cache[layer_index], cache.value_cache[layer_index]
    return cache[layer_index][0], cache[layer_index][1]


for layer_index in [0, 1, cfg.num_hidden_layers - 1]:
    keys, values = layer_kv(cache, layer_index)
    print(layer_index, tuple(keys.shape), tuple(values.shape))
```

Expected logical shape for every selected layer:

```text
K: (1, 2, 128, 64)
V: (1, 2, 128, 64)
```

The cache has 2 heads, not 14. That is the storage effect of GQA.

### Experiment 3 — measure live tensor bytes

```python
def tensor_bytes(tensor):
    return tensor.numel() * tensor.element_size()


measured_bytes = 0
for layer_index in range(cfg.num_hidden_layers):
    keys, values = layer_kv(cache, layer_index)
    measured_bytes += tensor_bytes(keys) + tensor_bytes(values)

formula_bytes = kv_cache_bytes(
    layers=cfg.num_hidden_layers,
    batch_size=input_ids.shape[0],
    cached_tokens=input_ids.shape[1],
    kv_heads=cfg.num_key_value_heads,
    head_dim=head_dim,
    bytes_per_value=torch.tensor([], dtype=dtype).element_size(),
)

print("Measured tensor bytes:", measured_bytes)
print("Formula bytes:", formula_bytes)
print("Match:", measured_bytes == formula_bytes)
print("Cache MiB:", measured_bytes / 2**20)
```

For FP16:

$$
2\times24\times1\times128\times2\times64\times2
=786{,}432\ \text{bytes}=0.75\ \text{MiB}.
$$

An otherwise identical 14-KV-head MHA configuration would need:

$$
0.75\times\frac{14}{2}=5.25\ \text{MiB}.
$$

### Experiment 4 — append one decoded position

The first generated token comes from the last prefill logits. Feed it back with the cache and an explicit cache position:

```python
first_generated_id = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
before = cache.get_seq_length()
attention_mask = torch.ones((1, before + 1), dtype=torch.long, device=device)
cache_position = torch.tensor([before], dtype=torch.long, device=device)

with torch.inference_mode():
    decode_outputs = model(
        input_ids=first_generated_id,
        attention_mask=attention_mask,
        past_key_values=cache,
        cache_position=cache_position,
        use_cache=True,
        return_dict=True,
    )

keys, values = layer_kv(cache, 0)
print("Before:", before)
print("After:", cache.get_seq_length())
print("Decode logits:", tuple(decode_outputs.logits.shape))
print("Layer 0 K/V:", tuple(keys.shape), tuple(values.shape))
```

The sequence dimension should grow from 128 to 129 while decode logits have shape `[1, 1, 151936]`.

## 8. Logical bytes versus GPU memory counters

The formula counts live K/V tensor payloads. It does not predict an exact `nvidia-smi` delta.

Differences arise because:

- PyTorch’s allocator can reserve more memory than live tensors use;
- a dynamic cache can allocate replacement tensors while growing;
- CUDA libraries use workspaces;
- model weights and temporary activations occupy memory; and
- serving engines often preallocate a cache pool.

On CUDA, compare:

```python
torch.cuda.synchronize()
allocated_mib = torch.cuda.memory_allocated() / 2**20
reserved_mib = torch.cuda.memory_reserved() / 2**20
print("PyTorch allocated MiB:", allocated_mib)
print("PyTorch reserved MiB:", reserved_mib)
```

`memory_allocated` tracks live tensor allocations managed by PyTorch. `memory_reserved` includes allocator-held blocks available for reuse. Neither is the same as the mathematical cache payload.

## 9. Dynamic, static, and paged allocation

Three requests may currently hold 128, 1,000, and 2,050 tokens while each allows a maximum of 4,096.

![Dynamic, static, and paged cache allocation make different space and execution trade-offs](assets/module-12/cache-allocation-strategies.svg)

### Dynamic cache

A dynamic cache grows with each sequence. It avoids reserving the maximum context immediately, but growth can involve concatenation, allocation, and copying depending on the implementation.

### Static cache

A static cache reserves a predetermined maximum shape. Stable addresses and shapes can help compilation, but short requests leave many reserved slots unused.

### Paged cache

A paged design divides KV storage into fixed-size physical blocks. A request’s logical blocks can map to noncontiguous physical blocks through a block table.

![A logical sequence maps to noncontiguous physical KV blocks](assets/module-12/paged-kv-blocks.svg)

For a block size of four tokens, a 10-token request needs three blocks. The final block has two unused token slots; this is internal fragmentation, but it is much smaller than reserving the full maximum sequence length.

Paging is compatible with preallocating a large GPU cache pool. The engine can reserve physical blocks up front and assign them to requests as needed without allocating new CUDA memory per token.

## 10. Cache placement across multiple GPUs

Multiple GPUs do not automatically create one larger cache address space. Cache placement depends on the parallelism strategy:

- tensor parallelism may shard attention heads and their cache state;
- pipeline parallelism places each layer’s cache with the GPU responsible for that layer;
- GQA/MQA can complicate head sharding when KV-head count is smaller than the tensor-parallel degree; and
- replicated model instances maintain independent caches for their own requests.

Capacity must be calculated per rank using the actual engine’s partitioning rules. Aggregate VRAM alone does not determine supported context or concurrency.

## 11. Knowledge check

<details>
<summary>1. Why are earlier queries not normally cached for incremental decode?</summary>

Each earlier query already produced its position’s attention output. The new query needs historical keys and values, not historical queries.

</details>

<details>
<summary>2. A model has 16 query heads and 4 KV heads. Which attention family is this?</summary>

Grouped Query Attention (GQA).

</details>

<details>
<summary>3. If cached token count doubles and every other term stays fixed, what happens to logical KV bytes?</summary>

They double. Cache storage is linear in token count.

</details>

<details>
<summary>4. Why can a paged cache serve variable-length requests more efficiently than full static reservation?</summary>

It assigns fixed-size physical blocks as sequences grow instead of reserving one maximum contiguous region per request. Only the final block can be partially unused.

</details>

## Mental model

Every cached token contributes one K vector and one V vector per layer and KV head. Multiply those dimensions by element size to get logical bytes. GQA and MQA reduce the KV-head term. Concurrency increases the sum of live cached tokens. The serving engine then decides how those logical tensors map onto reserved GPU memory through dynamic, static, or paged allocation.

## References

- [Hugging Face — cache explanation](https://huggingface.co/docs/transformers/main/cache_explanation)
- [Qwen2.5-0.5B-Instruct configuration](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json)
- [Fast Transformer Decoding: One Write-Head Is All You Need](https://arxiv.org/abs/1911.02150)
- [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)
- [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)
