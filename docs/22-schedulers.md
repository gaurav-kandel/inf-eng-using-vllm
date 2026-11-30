# Module 22 — vLLM V1 Scheduler Internals

Module 21 built a continuous-batching scheduler with token and KV-cache limits. This chapter follows the harder path: what happens when a running request needs cache capacity and allocation fails?

The durable control cycle is:

\[
\text{schedule} \rightarrow \text{execute} \rightarrow \text{update state} \rightarrow \text{schedule again}
\]

## 1. Scheduler state

| State | Example | Meaning |
| --- | --- | --- |
| Running requests | `[A, B, C]` | Already admitted |
| Waiting requests | `[D, E]` | Awaiting admission or resumption |
| Token budget | 8 | New positions allowed this iteration |
| KV capacity | 3 blocks | Persistent storage for cached K/V |

For ordinary autoregressive work:

\[
\text{pending} = \text{known tokens} - \text{computed tokens}
\]

A request with 10 prompt tokens, 3 accepted generated tokens, and 12 computed positions has one pending position. A 1,000-token prompt with 400 computed positions has 600 pending positions and may be processed in chunks.

## 2. The scheduling loop

The scheduler first considers running work, then admits eligible waiting work if token, sequence, and cache constraints permit. It produces a plan; the model runner executes it; the engine reconciles the result.

![The scheduler repeatedly selects, allocates, executes, and updates](assets/module-22/scheduler-loop.svg)

Production vLLM includes additional branches for speculative decoding, encoder inputs, asynchronous scheduling, distributed execution, and cache connectors. The conceptual order remains useful when reading the source.

## 3. Running requests are considered first

Suppose:

```text
running = [A, B, C]
waiting = [D, E]
token budget = 8
```

| Request | Pending | State |
| --- | ---: | --- |
| A | 1 | decode |
| B | 1 | decode |
| C | 5 | partial prefill |
| D | 12 | waiting |
| E | 3 | waiting |

With sufficient cache capacity, one plan is A=1, B=1, C=5, D=1. D can begin prefill while A, B, and C remain active. That is continuous batching—but the plan is valid only if the cache manager can support every scheduled position.

## 4. What `allocate_slots()` decides

Conceptually, the scheduler asks the KV Cache Manager to secure storage:

~~~python
new_blocks = kv_cache_manager.allocate_slots(request, num_new_tokens)
~~~

Allocation can succeed without a new block when the request already owns a partially filled block. If capacity is unavailable, the documented V1 interface can return `None`.

- **KV Cache Manager:** can this request obtain safe storage?
- **Scheduler:** if not, which work waits or which request is preempted?

## 5. Allocation failure and preemption

Consider three full physical blocks:

| Request | Computed | Blocks | Pending |
| --- | ---: | ---: | ---: |
| A | 4 | 1 | 1 |
| B | 4 | 1 | 1 |
| C | 4 | 1 | 1 |

A needs a new block, but the pool has none. Under an FCFS-like policy, the scheduler generally preserves earlier work and chooses the last-admitted eligible running request—C in this example—as the victim.

![An allocation failure can trigger preemption and a retry](assets/module-22/allocation-failure-preemption.svg)

C’s cache references are released and C returns to waiting. A can retry allocation. C’s token history remains available, but its GPU-side K/V computation may have to be rebuilt when C resumes.

> Preemption does not require the user to resubmit the prompt. It can require the engine to repeat internal Transformer computation.

## 6. FCFS and priority choose victims differently

| Policy | Favours | Typical victim under pressure |
| --- | --- | --- |
| FCFS | Earlier admitted requests | Last-admitted eligible running request |
| Priority | Numerically lower priority value | Lowest-priority eligible request; later arrival breaks ties |

For A `(arrival=1, priority=10)`, B `(2, 0)`, and C `(3, 5)`:

- FCFS retains A most strongly and selects C first.
- Priority retains B most strongly; A has the weakest priority despite arriving first.

![FCFS and priority rank the same running requests differently](assets/module-22/preemption-policy.svg)

Real victim selection can also be affected by request eligibility and scheduler constraints. The diagram isolates policy ordering.

## 7. Chunked work is still active work

If a request has 1,000 pending prompt positions and only 256 token-budget positions remain, the scheduler can assign 256 and leave 744 for later iterations. A decode request can potentially consume one position while the long prompt consumes the other 255.

This is chunked prefill. Some configurations additionally check whether a waiting request’s full input can fit before initial admission, so chunked execution does not imply every oversized input is admissible.

## 8. Why running can return to waiting

Without pressure, the lifecycle looks like `waiting → running → finished`. Preemption adds a return edge:

![A preempted request returns to waiting and may later resume](assets/module-22/request-lifecycle.svg)

Under FCFS, a preempted request is commonly returned to the front of the waiting queue so later arrivals do not unfairly jump ahead. Under priority scheduling, reinsertion follows priority and arrival ordering.

## 9. Recompute-preemption lab

The companion notebook implements a three-block pool:

- A owns one full block and needs one decode position.
- B owns a partially filled block and needs one position.
- C owns one full block and is the last-admitted running request.

The experiment proceeds as follows:

1. A’s allocation fails.
2. FCFS selects C as the victim.
3. C releases its block and moves to the front of waiting.
4. C retains generated token history but resets computed progress.
5. A obtains the released block; B uses its existing free slot.
6. A and B finish and release their blocks.
7. C resumes and recomputes its known sequence.

~~~python
victim = running.pop()
pool.release(victim)
victim.computed = 0
waiting.insert(0, victim)
~~~

Real vLLM may recover some computation through prefix caching or an external KV connector. It also handles tentative allocations, asynchronous output, cache groups, and other cases omitted by the teaching simulator.

## 10. Reading the real `schedule()` function

| Name | Why it matters |
| --- | --- |
| `self.running` | admitted requests |
| `self.waiting` | new and preempted requests |
| `token_budget` | remaining positions this iteration |
| `allocate_slots` | obtain cache capacity |
| `preempted_req` | victim selected under pressure |
| `num_scheduled_tokens` | per-request plan |
| `update_from_output` | reconcile execution results |

Educational pseudocode:

~~~python
for request in running:
    n = min(request.pending, token_budget)
    while n and not can_allocate(request, n):
        victim = choose_victim(running, policy)
        preempt(victim)
        if victim is request:
            break
    if request.is_running and can_allocate(request, n):
        allocate(request, n)
        scheduled[request.id] = n
        token_budget -= n

for request in eligible_waiting:
    if token_budget == 0 or running_count == max_num_seqs:
        break
    admit_if_feasible(request)
~~~

This is an architectural sketch, not copied vLLM code and not executable as written.

## 11. Execution and state reconciliation

If the scheduler returns `{"A": 1, "B": 4}`, it has planned five positions. After successful GPU execution:

- A’s computed count advances by one;
- B’s advances by four;
- completed prefills can produce their first output token;
- decode requests may generate another token or stop;
- finished requests release cache resources;
- waiting work becomes eligible in a later round.

Planning is not execution. State must advance from actual model-runner output, especially with asynchronous scheduling.

## 12. Performance consequences

Increasing `max_num_seqs` may improve GPU utilization until KV pressure causes frequent preemption. Then GPU time is spent rebuilding old state instead of processing new positions.

| Setting | Primary control |
| --- | --- |
| `max_num_batched_tokens` | computation scheduled per iteration |
| `max_num_seqs` | concurrently scheduled sequences |
| `gpu_memory_utilization` / `kv_cache_memory_bytes` | memory budget or explicit KV capacity |

The objective is useful throughput with acceptable latency and little recomputation—not simply maximizing every limit.

## Knowledge check

<details>
<summary>Reveal the answers</summary>

1. `(10 + 3) - 12 = 1` pending position.
2. Under FCFS, the last-admitted eligible running request is the typical victim.
3. Generated token history is retained; GPU K/V computation may need rebuilding.
4. Token budget can remain unused when KV capacity or another constraint blocks work.

</details>

## Mental model

1. Running and waiting are scheduling states, not one-way phases.
2. Token budget limits work this round; KV capacity limits persistent state.
3. Allocation failure is reported by the cache manager and resolved by scheduler policy.
4. Preemption preserves request history but can sacrifice computed K/V state.
5. Excessive preemption converts useful GPU capacity into recomputation.

### References

- [vLLM V1 architecture](https://docs.vllm.ai/en/latest/design/arch_overview/)
- [V1 scheduler API](https://docs.vllm.ai/en/latest/api/vllm/v1/core/sched/scheduler/)
- [Scheduler source](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py)
