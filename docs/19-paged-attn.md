# Module 19 — PagedAttention: Logical Blocks, Physical Blocks, and Block Tables

PagedAttention solves a memory-layout problem: a request needs a logically continuous KV cache, but a shared GPU cache pool does not need to reserve one large contiguous region for every request.

The central idea is simple:

> Logical blocks describe the request's token order. A block table maps those logical blocks to physical blocks in a shared GPU pool.

This chapter builds that mapping, checks token addresses, implements a small allocator, and verifies that paged storage produces the same attention result as a contiguous cache.

## 1. Why page the KV cache?

Suppose three requests have current lengths 10, 100, and 2,000 tokens, while each is allowed to grow to 4,096 tokens. A naive reservation assigns 12,288 token slots even though only 2,110 positions currently contain data. That is about 17.2% useful capacity.

![Naive reservation compared with demand-based blocks](assets/module-19/paged-cache-motivation.svg)

*Pause and predict:* where is unused capacity concentrated when a request grows in fixed-size blocks? It is mostly in the final block of each request, instead of throughout the unused tail of a maximum-length reservation.

Paged allocation does not mean allocating GPU memory with `torch.empty()` for every token. A serving engine generally creates a physical KV-cache pool once, then assigns and releases fixed-size blocks from that pool.

## 2. KV blocks: the vocabulary

A KV-cache block stores a fixed number `S` of token positions. With `S = 4`, a 10-token request needs `ceil(10 / 4) = 3` logical blocks:

| Logical block | Token positions | Used slots |
| --- | --- | ---: |
| 0 | 0–3 | 4 |
| 1 | 4–7 | 4 |
| 2 | 8–9 | 2 |

The last block has two unused slots. A KV-cache block is a storage unit for token K/V vectors; it is not the same thing as a CUDA thread block.

## 3. Logical blocks versus physical blocks

Imagine a pool with physical blocks numbered 0 through 11. Request A can receive physical blocks 7, 2, and 9 in that order. Its block table is:

```text
logical block:   0   1   2
physical block:  7   2   9
```

The physical blocks may be scattered in the pool, but the request still sees a continuous logical sequence.

![A request's logical blocks mapped into scattered physical blocks](assets/module-19/logical-to-physical-map.svg)

The block table is metadata. The K/V vectors remain in the GPU-resident physical pool; the table tells the attention implementation where to find them.

## 4. The address calculation

For token position `t` and block size `S`:

```text
logical_block = t // S
offset        = t % S
physical_block = block_table[logical_block]
```

For token 9 with `S = 4` and block table `[7, 2, 9]`:

| Calculation | Result |
| --- | ---: |
| `9 // 4` | logical block 2 |
| `9 % 4` | offset 1 |
| `block_table[2]` | physical block 9 |

![Token position 9 resolves through a block table](assets/module-19/token-address-lookup.svg)

In a toy flattened layout, physical block 9 and offset 1 correspond to slot `9 * 4 + 1 = 37`. Production layouts may use different strides, head orders, packing, or kernel-specific representations; the logical-to-physical lookup remains the same.

## 5. Why attention is mathematically unchanged

For one query and historical keys and values:

\[
O = \operatorname{softmax}\left(\frac{QK^T}{\sqrt{d}}\right)V
\]

An educational implementation can gather K/V vectors from physical blocks into logical token order and then apply ordinary attention. A production paged-attention kernel can read physical blocks directly and accumulate the result without first assembling one large contiguous tensor.

![Contiguous and paged paths produce the same logical K/V sequence](assets/module-19/paged-attention-equivalence.svg)

For example, a single layer may use:

```text
K_pool: [physical_blocks, kv_heads, slots_per_block, head_dim]
V_pool: [physical_blocks, kv_heads, slots_per_block, head_dim]
```

With 12 physical blocks, 2 KV heads, 4 slots per block, 64 features per head, and FP16 values, the two K/V pools require:

```text
2 (K and V) × 12 × 2 × 4 × 64 × 2 bytes = 12,288 bytes = 12 KiB
```

This is an intentionally straightforward educational layout. Real vLLM backends may choose different dimensions and packing.

## 6. A small cache manager

The companion notebook implements the same lifecycle with NumPy arrays when available and Python metadata:

1. allocate a physical block when a request enters a new logical block;
2. write one K/V vector at the resolved physical address;
3. gather vectors in logical token order for an educational correctness check;
4. release the request's blocks so later requests can reuse them.

The essential write operation is:

~~~python
position = lengths[request_id]
if position % block_size == 0:
    physical = free_blocks.pop(0)
    block_tables[request_id].append(physical)

logical = position // block_size
offset = position % block_size
physical = block_tables[request_id][logical]
k_pool[physical, :, offset, :] = k
v_pool[physical, :, offset, :] = v
lengths[request_id] += 1
~~~

The mapping is usually maintained as scheduling metadata. The model runner receives the token and cache metadata needed for execution; it does not need to copy the complete historical cache from CPU to GPU every iteration.

## 7. Experiment: non-contiguous allocation

Use a deliberately ordered free list `[7, 2, 9, 5, ...]`, create request A, and append 10 positions. The expected result is:

```text
Request A length: 10
Block table: [7, 2, 9]
Physical blocks free: 9
```

The final two addresses are:

```text
Token  8 -> logical block 2, physical block 9, offset 0
Token  9 -> logical block 2, physical block 9, offset 1
```

The notebook prints these values rather than fabricating output in this chapter.

## 8. Experiment: contiguous and paged attention agree

Keep the original K/V vectors in token order as a reference. Then retrieve the same vectors through the block table. If the address mapping is correct, both tensors have the same logical order and attention agrees within numerical tolerance.

```text
contiguous K shape: (2, 10, 64)
paged K shape:      (2, 10, 64)
storage matches:    True
attention matches:  True
```

The proof is about memory management, not kernel performance: physically scattering blocks must not change which historical K/V vector belongs to each logical token.

## 9. Releasing and reusing blocks

When request A finishes, its block table can be removed and its physical blocks returned to the free list. A later request can receive those blocks. A simple allocator may append released blocks to the end of the free list, so the next request need not receive the same first block.

![Physical blocks move through allocation, use, release, and reuse](assets/module-19/block-allocator-lifecycle.svg)

This is separate from prefix caching. A production cache manager may retain fully computed blocks and reuse them for a later request with a matching prefix. Immediate free-list reuse and prefix-cache reuse are different lifecycle policies.

## 10. How much capacity does paging save?

For three requests with maximum length 4,096 and block size 16:

| Request | Actual tokens | Allocated blocks | Capacity |
| --- | ---: | ---: | ---: |
| A | 100 | 7 | 112 |
| B | 1,000 | 63 | 1,008 |
| C | 2,050 | 129 | 2,064 |
| **Total** | **3,150** | **199** | **3,184** |

A naive maximum-length reservation assigns `3 × 4,096 = 12,288` slots. The paged assignment reserves 3,184 slots, leaving 34 slots unused inside final blocks. Under these assumptions, assigned capacity falls by about 74.1%:

\[
1 - \frac{3184}{12288} \approx 0.741
\]

This is not a promise that a running server's total GPU allocation drops by 74.1%. The physical cache pool may already be preallocated; paging improves utilization of that pool. Other dynamic cache designs can also avoid full maximum-length reservation.

## 11. Where this fits in vLLM

| Responsibility | Representative component |
| --- | --- |
| Allocate and release KV blocks | [KV Cache Manager](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/kv_cache_manager.py) |
| Manage cache types | [Single-Type Cache Manager](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/single_type_kv_cache_manager.py) |
| Coordinate cache groups | [KV Cache Coordinator](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/kv_cache_coordinator.py) |
| Prepare model inputs and mappings | [GPU Model Runner](https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu_model_runner.py) |
| Read K/V during attention | [Triton attention backend](https://github.com/vllm-project/vllm/blob/main/vllm/v1/attention/backends/triton_attn.py) |

Keep the conceptual boundary clear:

- **KV Cache Manager:** which physical blocks belong to each request?
- **Model Runner:** which tokens and cache metadata should execute?
- **Attention backend:** how should the GPU fetch K/V and compute attention efficiently?

The historical PagedAttention documentation is not a complete description of every current V1 execution path. Current attention backends own the computation, while some attention operations provide cache-layout helpers.

## 12. Knowledge check

<details>
<summary>Reveal the answers</summary>

1. With block size 16 and token position 37: logical block 2, offset 5.
2. In `[7, 2, 9]`, logical block 1 is physical block 2.
3. No. An optimized kernel can read physical blocks directly; gathering is the educational reference path.
4. Releasing blocks makes storage available to other requests and cache-reuse policies.

</details>

## Mental model

1. A KV block holds a fixed number of token positions.
2. Logical blocks preserve a request's sequence order.
3. Physical blocks are reusable locations in a shared GPU pool.
4. A block table maps logical blocks to physical blocks.
5. Attention uses that mapping to read the right K/V vectors without requiring each request to occupy one contiguous region.

The address calculation to remember is:

\[
\boxed{\text{logical}=t//S,\quad \text{offset}=t\bmod S,\quad \text{physical}=\text{table}[\text{logical}]}
\]

### Further reading

- [vLLM and PagedAttention paper](https://arxiv.org/abs/2309.06180)
- [vLLM Paged Attention design](https://docs.vllm.ai/en/latest/design/paged_attention/)
- [vLLM V1 KV Cache Manager](https://docs.vllm.ai/en/stable/api/vllm/v1/core/kv_cache_manager/)
