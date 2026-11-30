# Module 23 — Chunked Prefill and Automatic Prefix Caching

Two optimizations address different serving problems:

| Optimization | What it changes | Problem solved |
| --- | --- | --- |
| **Chunked prefill** | Distributes remaining prompt work across iterations | Scheduling fairness and responsiveness |
| **Automatic Prefix Caching (APC)** | Reuses valid previously computed K/V states | Repeated prefix computation |

The combined mental model is:

\[
\text{prompt} - \text{reusable prefix} = \text{remaining prefill scheduled in chunks}
\]

## 1. Why long prefills need chunking

Suppose five requests are decoding and each needs one position. A new request F arrives with an 8,000-token prompt. If F monopolizes the GPU until its entire prefill completes, the five streaming requests experience an inter-token latency spike.

With a per-iteration token budget of 2,048, the five decode positions leave:

\[
2048 - 5 = 2043
\]

positions for F.

| Iteration | Decode positions | F prefill | Cumulative F prefill |
| --- | ---: | ---: | ---: |
| 1 | 5 | 2,043 | 2,043 |
| 2 | 5 | 2,043 | 4,086 |
| 3 | 5 | 2,043 | 6,129 |
| 4 | 5 | 1,871 | 8,000 |

![A long prefill is interleaved with decode work](assets/module-23/chunked-prefill-timeline.svg)

Chunking does not reduce total prompt computation. It changes when that work runs. F’s K/V state persists between chunks, so iteration 2 continues from iteration 1 rather than recomputing it.

## 2. Mixed prefill and decode batches

Supported vLLM paths can execute decode and prefill positions in one model-runner batch:

```text
A: 1 decode position
B: 1 decode position
F: 1,022 prefill positions
total: 1,024 positions
```

Each position still attends only to valid context from its own request. Mixing can improve utilization because prefill often has substantial matrix-multiplication work while decode often stresses model-weight and KV-cache bandwidth.

## 3. Chunk size trades TTFT against ITL

| Choice | Potential benefit | Potential cost |
| --- | --- | --- |
| Smaller chunks | More frequent decode opportunities | More iterations and scheduling overhead; TTFT may grow |
| Larger chunks | More prefill work per launch | Longer iterations; streaming ITL may worsen |

`max_num_batched_tokens` strongly influences this trade-off, but admission, fairness, KV capacity, and model-specific constraints also affect the actual chunk.

## 4. Why repeated prefixes are expensive

Suppose three customer-support requests share a 2,000-token system prompt. Without reuse, the engine performs 6,000 prefix-token positions of Transformer work. With a valid cache hit, later requests can reuse computed K/V for the shared prefix and process only their distinct suffixes.

![Three requests reuse one computed system-prefix cache](assets/module-23/shared-prefix-reuse.svg)

Prefix caching saves Transformer computation, not merely tokenization. Tokens are cheap to recover; layer-by-layer K/V states are the expensive reusable result.

## 5. Reuse requires matching preceding context

In causal attention, a token’s representation depends on all preceding tokens. Therefore, identical local block tokens are not sufficient when earlier context differs.

| Logical block | Request A | Request B | Reusable? |
| --- | --- | --- | --- |
| 0 | A B C D | A B C D | yes |
| 1 | E F G H | E F X H | no |
| 2 | I J K L | I J K L | no |

Block 2 has identical local tokens, but block 1 changed the prefix chain. vLLM’s cache identity conceptually incorporates preceding context, block tokens, and relevant isolation identity such as cache salts.

![A mismatch breaks reuse for that block and every later block](assets/module-23/prefix-chain.svg)

## 6. Teaching model: full-block cache hits

With block size four:

```text
cached:  A B C D | E F G H | I J K L
new:     A B C D | E F G H | I J X Y
          hit       hit       miss
```

Eight prompt positions are reusable and four require computation:

\[
\text{uncomputed prompt} = 12 - 8 = 4
\]

This full-block model explains the lookup clearly. Some current architectures and cache configurations support more advanced alignment behavior.

## 7. Combining both optimizations

Now combine them:

- B’s prompt length: 1,000;
- reusable prefix: 600;
- remaining prefill: 400;
- token budget: 256;
- one concurrent decode request: 1 position per iteration.

The prefill capacity per iteration is `256 - 1 = 255`.

| Stage | Computed prompt | Remaining prompt |
| --- | ---: | ---: |
| New request | 0 | 1,000 |
| After prefix lookup | 600 | 400 |
| After chunk 1 | 855 | 145 |
| After chunk 2 | 1,000 | 0 |

![Prefix reuse skips work before chunking schedules the remainder](assets/module-23/cache-then-chunk.svg)

Prefix caching determines how much work can be skipped. Chunked prefill determines how the remaining work is distributed.

## 8. Companion lab

The notebook contains two CPU-only components:

1. a block-aligned prefix cache using exact prefix tuples;
2. a scheduler that prioritizes decode positions and uses remaining budget for prefill.

The matching rule is:

~~~python
def matching_prefix_length(self, tokens):
    matched = 0
    for end in range(self.block_size, len(tokens) + 1, self.block_size):
        if tuple(tokens[:end]) not in self.cached_prefixes:
            break
        matched = end
    return matched
~~~

The scheduling calculation is:

~~~python
remaining = prompt_length - cached_prefix
prefill_capacity = token_budget - decode_requests
iterations = ceil(remaining / prefill_capacity)
~~~

The simulator counts scheduling iterations, not wall-clock time. A larger budget can require fewer rounds while each round takes longer, so real TTFT and ITL still require measurement.

## 9. What prevents a cache hit?

- a token mismatch;
- different preceding context;
- eviction of the cached block;
- incompatible model, adapter, multimodal, or cache identity;
- insufficient reusable alignment for the active cache configuration;
- isolation salts intentionally preventing cross-tenant reuse.

APC primarily avoids repeated prefill work. It does not automatically make every later decode step faster.

## 10. Where this maps to vLLM

| Component | Responsibility |
| --- | --- |
| [Scheduler](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py) | token budgets and partial prefills |
| [KV Cache Manager](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/kv_cache_manager.py) | cached-block lookup and slot allocation |
| [Block Pool](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/block_pool.py) | block identities, hashes, and reusable storage |
| [Scheduler configuration](https://github.com/vllm-project/vllm/blob/main/vllm/config/scheduler.py) | chunking and scheduling limits |
| [Prefix caching design](https://docs.vllm.ai/en/latest/design/prefix_caching/) | lookup, references, and eviction |

Conceptually:

```text
lookup reusable blocks
→ advance computed-token progress
→ calculate remaining prompt work
→ choose a chunk within token budget
→ allocate KV slots
→ execute
```

## Knowledge check

<details>
<summary>Reveal the answers</summary>

1. A 1,000-token prompt with 600 cached positions has 400 positions left to compute.
2. Chunked prefill changes how remaining work is scheduled, not model weights or attention semantics.
3. Identical local block tokens cannot be reused when preceding context differs.
4. Prefix caching mainly avoids repeated matching-prefix computation; it does not accelerate every decode operation.

</details>

## Mental model

1. Cache lookup advances valid computed-token progress without new model execution.
2. The scheduler computes the remaining prompt positions.
3. Decode work consumes its share of the iteration budget.
4. The remaining budget forms the next prefill chunk.
5. The request’s KV state persists so later chunks continue from earlier work.
