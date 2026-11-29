# Module 21 — Continuous Batching: Scheduling and Execution

Module 20 showed how the KV Cache Manager allocates, reuses, evicts, and releases physical blocks. This chapter connects that manager to the scheduler.

The central question is:

> After each GPU forward pass, which requests run next, and how many token positions can each request contribute?

For ordinary autoregressive work, the core calculation is:

\[
\text{pending positions} = \text{known tokens} - \text{computed tokens}
\]

This lets one scheduler handle both chunked prefill and decode. Prefill usually has many pending positions; ordinary decode usually has one.

## 1. Known tokens and computed tokens

Suppose a five-token prompt has not run through the model yet:

| State | Known | Computed | Pending |
| --- | ---: | ---: | ---: |
| Before prefill | 5 | 0 | 5 |
| After prefill produces token 1 | 6 | 5 | 1 |
| After decode 1 produces token 2 | 7 | 6 | 1 |
| After decode 2 produces token 3 | 8 | 7 | 1 |

`Known` includes the prompt and generated token IDs available to the request. `Computed` counts positions whose Transformer forward computation is complete. A newly generated token becomes known first and is normally processed on the next forward pass.

![Prefill and decode are both pending-token calculations](assets/module-21/pending-token-accounting.svg)

The final generated token does not need another pass if generation stops immediately after it is produced.

## 2. Prefill and decode share one scheduling abstraction

Request A may have five unprocessed prompt positions. Request B may have one newly generated position waiting for computation. A single iteration can schedule both:

```text
A: 5 pending positions
B: 1 pending position
total: 6 scheduled positions
```

They execute the same Transformer. The difference is how many new positions each request contributes and how much historical KV context each one already owns. Real vLLM also accounts for speculative decoding, multimodal inputs, cache reuse, and other model-specific constraints.

## 3. Three independent limits

A scheduler must satisfy more than a token budget:

1. **Token budget:** maximum new positions processed in this iteration. It resets every round.
2. **KV capacity:** physical cache space retained across rounds.
3. **Concurrent-sequence limit:** maximum number of admitted requests.

![Token budget, KV capacity, and sequence admission constrain different things](assets/module-21/three-scheduler-limits.svg)

For example, a token budget of six does not mean the KV cache stores only six tokens. Conversely, having room for six more positions does not help if no KV block or writable slot can hold their K/V state.

## 4. A five-iteration workload

Use this simplified FCFS-like policy: prefer running requests, then admit waiting requests when capacity permits.

| Request | Arrival | Prompt | Output wanted |
| --- | ---: | ---: | ---: |
| A | 1 | 5 | 3 |
| B | 1 | 3 | 2 |
| C | 2 | 7 | 2 |

Configuration:

- token budget: 6 positions per iteration;
- KV pool: 4 physical blocks;
- block size: 4 positions;
- maximum concurrent requests: 3.

### Iteration 1

A needs five prompt positions and B needs three. The scheduler gives A five and B one, filling the six-position token budget.

| Request | Computed | Known | Generated | Blocks |
| --- | ---: | ---: | ---: | ---: |
| A | 5 | 6 | 1 | 2 |
| B | 1 | 3 | 0 | 1 |
| C | 0 | 7 | 0 | 0 |

Three of four physical blocks are occupied.

### Iteration 2

A needs `6 - 5 = 1`, B needs `3 - 1 = 2`, and C arrives needing seven prompt positions. The first two consume three budget positions, leaving three for C.

| Scheduled positions | A | B | C | Total |
| --- | ---: | ---: | ---: | ---: |
| Iteration 2 | 1 | 2 | 3 | 6 |

Afterward, A has generated two tokens, B has completed its prompt and generated one, and C has computed three of seven prompt positions. The fourth KV block is now occupied.

### Iteration 3: KV capacity limits work

At the start, A needs one position, B needs one, and C needs four. The token budget is exactly six. But C’s current block has only one writable slot left and no physical block is free.

The scheduler can therefore schedule only:

```text
A: 1   B: 1   C: 1   = 3 positions
```

Three token-budget positions remain unused because KV capacity blocks the rest. A and B finish, release their blocks, and C remains active.

### Iterations 4 and 5

With A and B released, C can continue. Iteration 4 processes C’s remaining three prompt positions and produces output token 1. Iteration 5 processes one decode position and produces output token 2. The workload completes.

![Running requests join and leave the batch across scheduling iterations](assets/module-21/continuous-batch-timeline.svg)

This is continuous batching: the batch is a changing set of requests, not a fixed group that must start and finish together.

## 5. The scheduling equation

For a toy request `r`:

~~~python
needed = r.known - r.computed
available_in_owned_blocks = r.blocks * block_size - r.computed
max_by_memory = available_in_owned_blocks + free_blocks * block_size
n = min(needed, remaining_token_budget, max_by_memory)
~~~

The real vLLM V1 calculation is more involved because it accounts for shared blocks, cache groups, prefix hits, speculative tokens, multimodal work, and preemption. The educational equation exposes the relationship:

\[
n = \min(\text{pending work},\ \text{token budget},\ \text{KV-supported work})
\]

## 6. A CPU-only scheduler lab

The companion notebook implements:

- request arrival and waiting/running collections;
- `known`, `computed`, and generated-token state;
- a per-iteration token budget;
- physical block accounting;
- completion and block release;
- a five-iteration simulation;
- experiments that vary token budget, KV capacity, and maximum active sequences.

The mock runner advances counters rather than running a Transformer. That isolates scheduling behavior and avoids fabricating GPU benchmarks.

## 7. Three controlled experiments

Change one setting at a time with fresh request objects:

| Change | What it tests |
| --- | --- |
| Increase `token_budget` from 6 to 10 | Whether computation capacity was the bottleneck |
| Increase `num_blocks` from 4 to 8 | Whether KV capacity was the bottleneck |
| Reduce `max_num_seqs` from 3 to 2 | Whether admission concurrency was the bottleneck |

A larger token budget does not guarantee faster completion if KV capacity remains full. More KV blocks do not help if the token budget is exhausted. A sequence limit can leave both resources available while a request waits.

## 8. Scheduling is not execution

If the scheduler emits:

```text
{"A": 1, "B": 1, "C": 4}
```

that means six positions are planned for execution. It does not mean the GPU has already computed them.

| Component | Responsibility |
| --- | --- |
| Scheduler | Choose requests and token counts |
| Model runner | Execute Transformer work on the GPU |
| Engine update | Advance computed counts and process generated outputs |

This separation matters for asynchronous execution: state updates must reflect what the model runner actually completed, not merely what the scheduler planned.

![The scheduler, model runner, and state update form a repeated loop](assets/module-21/scheduler-state-loop.svg)

## 9. How this maps to vLLM V1

The V1 scheduler generally works with running and waiting requests. For standard autoregressive work, outstanding work is represented conceptually as:

\[
\Delta = \text{num\_tokens\_with\_spec} - \text{num\_computed\_tokens}
\]

`num_tokens_with_spec` includes speculative tokens when speculative decoding is active. In this notebook it reduces to prompt tokens plus accepted generated tokens.

| Source | Responsibility |
| --- | --- |
| [scheduler.py](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py) | Choose requests and scheduled token counts |
| [output.py](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/output.py) | Represent scheduling results |
| [kv_cache_manager.py](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/kv_cache_manager.py) | Check and allocate KV storage |
| [gpu_model_runner.py](https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu_model_runner.py) | Execute scheduled positions |

## Knowledge check

<details>
<summary>Reveal the answers</summary>

1. If known is 12 and computed is 11, one position is pending.
2. No. A token budget cannot create KV capacity.
3. No. Token budget resets each iteration; KV state persists across iterations.
4. The newly generated token is usually processed by the next decode forward pass.

</details>

## Mental model

Continuous batching is a repeated control loop:

1. Admit eligible requests.
2. Compute pending positions from known minus computed tokens.
3. Limit each request by token budget, KV capacity, and admission policy.
4. Execute the plan.
5. Update request state, generate outputs, and release finished blocks.

The batch changes every iteration, while the KV cache persists until blocks are released, reused, evicted, or preempted.
