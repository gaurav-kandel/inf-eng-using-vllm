# Module 20 — KV Cache Manager: Reuse, Eviction, and Preemption

Module 19 showed how a request maps logical KV blocks into a shared physical pool. This chapter asks what happens when many requests compete for that pool.

The four operations are different:

| Operation | Meaning | Effect on cached K/V |
| --- | --- | --- |
| **Allocation** | Assign an available physical block to new work | New K/V can be written |
| **Prefix reuse** | Use a matching computed prefix | Existing K/V is retained and shared |
| **Eviction** | Remove an inactive cache identity | Storage can be overwritten |
| **Preemption** | Pause an active request | Its cache references are released; recomputation may be needed |

> Eviction removes reusable cached data. Preemption interrupts a request that is still running.

## 1. Start with a small pool

Imagine six physical blocks, each holding four token positions. Request A needs eight tokens, so it receives blocks 0 and 1. Request B needs four tokens and receives block 2.

![A small pool starts with free blocks and assigns them to requests](assets/module-20/pool-allocation.svg)

The remaining blocks are free, but the manager must track more than “free” and “used.” It also needs to know which inactive blocks contain reusable prefixes and which active requests still reference each block.

## 2. Allocation and partial blocks

With block size four, a request with ten cached tokens owns three logical blocks. The final block has two unused slots. Token 11 can use the next slot in that block if the block is writable by that request. Once the block is full, the next token requires another physical block.

An allocation decision therefore considers:

- available physical blocks;
- blocks assigned to active requests;
- completed blocks that contain reusable prefixes;
- blocks that can safely be overwritten.

In current vLLM V1, `KVCacheManager.allocate_slots()` coordinates storage for newly scheduled token positions and can report insufficient capacity without implying a general CUDA out-of-memory error. The preallocated KV pool may be full while other GPU memory remains available.

## 3. Prefix reuse and block identity

Suppose User A sends the tokenized prefix `P Q R S | T U V W`. The engine computes two complete blocks. If User B later sends the exact same compatible prefix, B can reuse those K/V states instead of recomputing the eight prompt tokens.

![A completed prefix can be shared by a later request](assets/module-20/prefix-reuse.svg)

To decide whether a block is reusable, the cache needs an identity for the computed prefix. Conceptually:

~~~python
hash_block_0 = hash(("P", "Q", "R", "S"))
hash_block_1 = hash((hash_block_0, "T", "U", "V", "W"))
~~~

These are educational signatures, not vLLM’s exact hash implementation. Including the preceding prefix matters because causal attention makes the K/V representation of a token depend on its context.

## 4. Reference counts protect shared blocks

If requests A and B both use physical block 3, the manager must not overwrite it while either request is active.

```text
physical block 3
ref_count = 2
owners: A, B
```

When A finishes, the count becomes one and B remains protected. When B finishes, the count becomes zero. A zero count means no active request currently needs the block; it does not necessarily mean the stored K/V is immediately destroyed. The inactive block may remain in a free queue with its prefix identity available for reuse.

## 5. Eviction: reclaim inactive cached storage

Consider a six-block pool:

| Block | State |
| ---: | --- |
| 0–1 | actively referenced by A |
| 2 | actively referenced by B |
| 3–4 | inactive but prefix-cached |
| 5 | never used / free |

If a new request needs two blocks, the manager can take block 5 and one inactive cached block. Taking block 3 invalidates its old cache identity, then the physical storage can be overwritten. A and B continue uninterrupted because neither references block 3.

![Inactive cached blocks can be evicted, while active blocks stay protected](assets/module-20/eviction-boundary.svg)

If a later request asks for the evicted prefix, that prefix generally has to be computed again. Eviction happens at the cache-entry level; it does not interrupt an active request.

## 6. Free, cached, and evicted are not synonyms

A physical block can move through this lifecycle:

1. **Unused:** no active owner and no reusable identity.
2. **Allocated:** an active request references it.
3. **Inactive cached:** the request finishes, the reference count reaches zero, and the computed prefix remains identifiable.
4. **Reused:** another request matches the identity and increments the reference count.
5. **Evicted:** a new allocation takes the block, invalidates the old identity, and overwrites the storage.

The same physical address can therefore hold different logical prefixes at different times.

## 7. Preemption: what if every block is active?

Now suppose a three-block pool contains A on blocks 0 and 1 and B on block 2. A needs another block, but there is no free or inactive cached block to take.

The cache manager cannot overwrite B’s active block. The scheduler must either defer new work or preempt an active request according to policy.

![Preemption releases an active request’s references so another request can proceed](assets/module-20/preemption.svg)

For recompute preemption, the engine can retain B’s token IDs and generation state while releasing B’s GPU cache references. When B resumes, it rebuilds the needed K/V state from its retained token history. The user does not necessarily lose generated text; the expensive part is potentially losing GPU-side K/V computation.

Current vLLM V1 documentation describes recomputation as the default preemption approach rather than swapping the KV data to CPU memory. Prefix caching can reduce the amount of recomputation if matching blocks remain available.

## 8. Eviction versus preemption

Imagine ten blocks with this state:

| State | Count |
| --- | ---: |
| Actively referenced | 7 |
| Inactive but prefix-cached | 2 |
| Unused | 1 |

A two-block allocation can take the unused block and evict one inactive cached block. No active request is interrupted.

If all ten become actively referenced and another request needs capacity, eviction is no longer safe. The scheduler must defer work or preempt an active request.

> Eviction chooses a cache entry to invalidate. Preemption chooses a running request to suspend.

## 9. Educational cache manager

The companion notebook implements block bookkeeping without a model download or GPU. It uses an ordered available queue, prefix signatures, reference counts, request-to-block mappings, reuse, eviction, and a small preemption simulation.

The key allocation pattern is:

~~~python
if signature in cached_signatures:
    block_id = cached_signatures[signature]
    ref_counts[block_id] += 1
else:
    block_id = take_oldest_available_block()
    cached_signatures.pop(old_signature, None)  # eviction, if needed
    cached_signatures[signature] = block_id
    ref_counts[block_id] = 1
~~~

This lab intentionally manages identities and ownership before adding actual K/V tensors. It makes the lifecycle visible and avoids confusing storage layout with scheduling policy.

## 10. Preemption has a measurable cost

If a request has already processed 8,000 tokens and resumes without reusable K/V blocks, it may need to recompute those positions. Repeated preemption can therefore increase time to first token, end-to-end latency, and GPU work.

Increasing concurrency is not automatically beneficial. Throughput can improve while the GPU is better utilized, then flatten or decline once KV pressure causes repeated recomputation.

Monitor:

- KV-cache usage approaching capacity;
- running and waiting request counts;
- preemption counts;
- TTFT and end-to-end latency;
- repeated cache rebuilds.

For the illustrative model with 24 layers, 8 KV heads, head dimension 64, FP16, and 16 tokens per block:

\[
M_{\text{block}} = 2 \times 24 \times 8 \times 64 \times 16 \times 2 = 786{,}432\text{ bytes} = 768\text{ KiB}
\]

A pool of 4,096 such block units is about 3 GiB. Long prompts and concurrent generations can consume that capacity quickly.

## 11. Where to look in vLLM V1

| Responsibility | Representative source |
| --- | --- |
| Allocation, lookup, and release | [KV Cache Manager](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/kv_cache_manager.py) |
| Physical block bookkeeping and free queue | [Block Pool](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/block_pool.py) |
| Admission, scheduling, and preemption | [Scheduler](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py) |
| Prefix reuse and eviction design | [Automatic Prefix Caching](https://docs.vllm.ai/en/latest/design/prefix_caching/) |

When reading the source, recognize these responsibilities:

- `get_computed_blocks()` identifies reusable cached computation;
- `allocate_slots()` obtains storage for newly scheduled positions;
- `free()` releases a request’s references.

Exact signatures vary with cache architecture and vLLM release, but the separation of cache ownership from scheduling decisions is the durable mental model.

## 12. Knowledge check

<details>
<summary>Reveal the answers</summary>

1. A block with `ref_count = 0` may still contain a reusable prefix and can later be reused or evicted.
2. Two active requests sharing a prefix protect that block from overwrite.
3. Eviction invalidates inactive cached data; preemption interrupts an active request.
4. If every block is active, the scheduler can defer work or preempt according to policy.

</details>

## Mental model

The cache manager answers: **which physical blocks are free, shared, reusable, or safe to overwrite?**

The scheduler answers: **which requests may continue, wait, or be preempted?**

Together they preserve correctness under memory pressure: active K/V state is protected, reusable prefixes are exploited when possible, and recomputation is paid only when the system has no cheaper option.
