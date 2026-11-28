# Module 14 — Static, Dynamic, and Continuous Batching

Batching determines which requests share a model execution. It affects GPU utilization, throughput, queueing delay, KV-cache pressure, and the latency a user sees. This chapter builds the idea from a fixed cohort to the iteration-level scheduling used by modern LLM serving engines.

By the end, you should be able to:

- distinguish static, dynamic, and continuous batching;
- trace a small scheduler with arrivals and completions;
- explain why decode requests create natural scheduling points;
- separate a sequence limit from a token budget and a KV-cache limit; and
- measure the compute-side batching effect without confusing a GEMM microbenchmark with an end-to-end serving benchmark.

## 1. Why batch at all?

Suppose a 3-billion-parameter model is already resident on a GPU. A decode step for one request may contain one hidden-state row:

\[
X_{1\times4096}W_{4096\times4096}.
\]

If sixteen requests need their next token at the same scheduling point, the same weight matrix can be used for sixteen rows:

\[
X_{16\times4096}W_{4096\times4096}.
\]

The weight matrix is not replicated sixteen times. The larger matrix multiplication gives GPU kernels more parallel work and can amortize launch and memory costs. Total token throughput often rises, although one batch takes longer than one row and waiting to form a batch can increase latency.

![One decode row versus sixteen rows sharing one projection](assets/module-14/row-batching.svg)

*The useful unit is the token row being processed now. Batching increases work per kernel invocation while keeping the model weights shared.*

> **Pause and predict:** If the batch grows from 1 to 16, which quantity is most likely to increase: latency of that one GPU operation, total rows per second, or both?

## 2. Static batching: the cohort is fixed

Static batching chooses a cohort before execution and keeps its slots until the cohort completes. Consider four requests with different output lengths:

| Request | Output tokens | Meaning |
| --- | ---: | --- |
| A | 5 | needs five decode iterations |
| B | 2 | finishes after iteration 2 |
| C | 4 | finishes after iteration 4 |
| D | 1 | finishes after iteration 1 |

The fixed cohort runs for five iterations:

![Static batching keeps finished slots until the cohort ends](assets/module-14/static-batch.svg)

*A slot that becomes idle is not given to a new request under this policy. An optimized implementation may skip arithmetic for a finished sequence, but it still cannot admit a new sequence into that cohort.*

Static batching is useful for predictable offline work, especially when inputs and output lengths are similar. It becomes wasteful for online autoregressive generation because requests finish at different times. A fifth request arriving after D finishes must wait even though capacity appears in the cohort.

## 3. Dynamic batching: collect before launching

Dynamic batching collects requests during a short admission window, then launches a batch. A policy might collect for at most 10 ms or stop earlier when the batch reaches its target size:

![Dynamic batching groups arrivals at a batch boundary](assets/module-14/dynamic-admission.svg)

*A request that arrives after the launch boundary waits for a later batch. The exact window is a service policy choice.*

This improves utilization compared with launching every request alone, but it introduces a queueing trade-off. A longer window may create a more efficient batch and a longer wait for the earliest request. In this chapter, “dynamic batching” means admission at batch boundaries.

## 4. Continuous batching: change the cohort every iteration

Autoregressive generation gives the engine a repeated boundary:

1. choose eligible requests;
2. run the next model step for them;
3. sample or select the next token;
4. update progress and KV-cache state; and
5. remove finished requests and admit waiting work.

Continuous batching, also called iteration-level or in-flight batching, uses that boundary to change the active set. A finished request leaves immediately, and a waiting request may enter the next iteration if capacity and memory budgets allow it.

![Continuous batching replaces completed requests between decode iterations](assets/module-14/continuous-batch.svg)

Here is one consistent toy schedule. “Active during iteration” is evaluated before the iteration runs. Arrivals become eligible at the first iteration whose start time is at or after their arrival iteration.

| Iteration | Active during iteration | Event after iteration |
| ---: | --- | --- |
| 1 | A, B | A produces 1; B produces 1 |
| 2 | A, B, C | B reaches 2 and leaves |
| 3 | A, C | A produces 3; C produces 2 |
| 4 | A, C, D | C reaches 3 and leaves |
| 5 | A, D | D reaches 2 and leaves |
| 6 | A | A reaches 5 and leaves |

Requests: A arrives at 1 and needs 5 tokens; B arrives at 1 and needs 2; C arrives at 2 and needs 3; D arrives at 4 and needs 2. The maximum active set is three. Unlike a fixed cohort, C and D can use capacity released by completed requests.

The toy schedule abstracts away prompt prefill, variable kernel duration, and KV-cache block availability. Real engines use more constraints than this small policy.

## 5. A scheduler you can inspect

The simulator below models one decode iteration as one scheduling step. It is deliberately not a language model: it lets you inspect admission and completion without hiding the policy inside a framework.

```python
from dataclasses import dataclass


@dataclass
class Request:
    name: str
    arrival: int
    tokens_needed: int
    produced: int = 0


def simulate(request_specs, capacity=3, continuous=True):
    """Simulate decode-only scheduling with integer iteration arrivals."""
    waiting = [Request(*spec) for spec in request_specs]
    waiting.sort(key=lambda request: (request.arrival, request.name))
    active = []
    completed = {}
    history = []
    iteration = 1

    while waiting or active:
        arrivals = [request for request in waiting
                    if request.arrival <= iteration]
        for request in arrivals:
            waiting.remove(request)

        if continuous:
            while arrivals and len(active) < capacity:
                active.append(arrivals.pop(0))
            waiting.extend(arrivals)
            waiting.sort(key=lambda request: (request.arrival, request.name))
        elif not active:
            active = arrivals[:capacity]
            waiting.extend(arrivals[capacity:])
            waiting.sort(key=lambda request: (request.arrival, request.name))
        else:
            waiting.extend(arrivals)
            waiting.sort(key=lambda request: (request.arrival, request.name))

        running = [request.name for request in active]
        for request in active:
            request.produced += 1

        finished = [request for request in active
                    if request.produced >= request.tokens_needed]
        for request in finished:
            completed[request.name] = iteration

        history.append({
            "iteration": iteration,
            "running": running,
            "finished": [request.name for request in finished],
            "waiting": [request.name for request in waiting],
        })

        active = [request for request in active if request not in finished]
        iteration += 1

    return history, completed


requests = [("A", 1, 5), ("B", 1, 2), ("C", 2, 3), ("D", 4, 2)]
for name, continuous in [("Fixed", False), ("Continuous", True)]:
    history, completion = simulate(requests, capacity=3,
                                   continuous=continuous)
    print(name, completion)
    for step in history:
        print(step)
```

The simulator measures scheduling opportunities, not elapsed milliseconds. To make a real latency claim, you must measure prompt processing, decode work, queueing, synchronization, and output delivery on the target system.

## 6. Why LLM decode is a natural fit

An image classifier commonly performs one forward pass per request. An autoregressive generator may perform tens or hundreds of decode iterations. Each iteration is an opportunity to reconsider the active set while retaining the request’s prior keys and values in its KV cache.

This is the scheduling advantage of continuous batching. It is separate from the attention kernel and separate from KV-cache allocation. vLLM’s scheduler also accounts for prompt processing, token budgets, sequence limits, and available KV-cache blocks. The toy simulator leaves those details out so the admission idea stays visible.

## 7. Batch size has more than one limit

“Batch size” can mean several different limits:

| Limit | Question it answers |
| --- | --- |
| Active sequence limit | How many requests may be in the running set? |
| Scheduled-token budget | How many tokens may be processed in one engine iteration? |
| KV-cache capacity | How many key/value positions can fit in allocated cache blocks? |
| Temporary workspace | How much memory is available for kernels and runtime buffers? |

For example, a scheduler may allow at most 16 active sequences while allowing at most 2,048 scheduled tokens in one iteration. A long prompt can consume much of that token budget even before its first generated token appears.

![Sequence, token, and KV-cache constraints meet at admission](assets/module-14/admission-budgets.svg)

If a simplified cache has room for 20,000 logical token positions and active requests hold 4,000, 8,000, and 6,000 positions, then only 2,000 positions remain in the example:

\[
20{,}000-(4{,}000+8{,}000+6{,}000)=2{,}000.
\]

A new 4,000-token prompt cannot be admitted under that simplified budget. The engine may wait, chunk the prompt, or use a supported preemption or cache-management path. Paged KV-cache allocation reduces waste from requiring every request to reserve one large contiguous region, but it does not make GPU memory unlimited. See the [vLLM PagedAttention design notes](https://docs.vllm.ai/en/latest/design/paged_attention/) and the [scheduler configuration reference](https://docs.vllm.ai/en/latest/api/vllm/config/scheduler/) for current names and behavior.

## 8. Prefill and decode compete for iteration time

Suppose three requests are decoding one token each and a new request arrives with a 4,096-token prompt. Processing the whole prompt before returning to the existing requests can delay their next tokens. This is a decode stall.

Chunked prefill divides the prompt into smaller pieces, for example:

\[
4096=1024+1024+1024+1024.
\]

The engine can then interleave prompt work with decode work. Smaller chunks can increase scheduling overhead or reduce the efficiency of a large matrix multiplication. The practical goal is to balance time to first token for the new request, inter-token latency for existing requests, and total throughput.

![A long prefill can occupy a step; chunking creates scheduling boundaries](assets/module-14/prefill-decode.svg)

The exact policy is engine and version dependent. Current vLLM scheduler documentation describes a per-iteration scheduled-token limit and settings for maximum sequences and prefill admission intervals; consult the version you deploy before tuning them.

## 9. Compute experiment: a batched projection

The simulator shows when requests can share an iteration. The next experiment isolates one reason sharing can improve throughput: a larger matrix multiplication gives the GPU more token rows to process per launch.

This is a microbenchmark, not a full LLM benchmark. It omits attention, KV-cache reads, sampling, scheduling, queueing, and network delivery. It also requires CUDA. The notebook skips the experiment cleanly on a CPU-only machine.

```python
import statistics

import pandas as pd
import torch


def gpu_benchmark(fn, repeats=30, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_ms = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times_ms.append(start.elapsed_time(end))
    return statistics.median(times_ms)


if torch.cuda.is_available():
    dimension = 4096
    weight = torch.randn(dimension, dimension, device="cuda",
                         dtype=torch.float16)
    results = []
    for batch in [1, 2, 4, 8, 16, 32, 64, 128]:
        inputs = torch.randn(batch, dimension, device="cuda",
                             dtype=torch.float16)
        outputs = torch.empty(batch, dimension, device="cuda",
                              dtype=torch.float16)
        milliseconds = gpu_benchmark(
            lambda: torch.mm(inputs, weight, out=outputs)
        )
        seconds = milliseconds / 1000.0
        results.append({
            "batch": batch,
            "latency_ms": milliseconds,
            "rows_per_second": batch / seconds,
            "tflop_per_second": (2 * batch * dimension**2) / seconds / 1e12,
        })
    display(pd.DataFrame(results).round(3))
else:
    print("CUDA is unavailable; run this cell on a CUDA machine.")
```

As batch size rises, operation latency can rise while rows per second also rises. That is why a serving system must track both per-request latency and aggregate throughput. Do not copy benchmark numbers from this chapter: run the experiment on the exact GPU, driver, PyTorch build, dtype, and matrix shape you care about.

## 10. Why not always use the largest batch?

A large batch can amortize fixed launch overhead and expose more parallel work, but it can also:

- wait longer for arrivals;
- consume more KV-cache and workspace memory;
- lengthen one iteration for every request in that iteration; and
- allow a long prefill to delay decode work.

An illustrative fixed-overhead model makes the first trade-off concrete. If each of eight rows costs 0.10 ms and every launch has 0.08 ms overhead, eight separate launches cost 1.44 ms while one combined launch costs 0.88 ms. This is a teaching model, not a prediction of T4 performance.

![Batching amortizes fixed launch overhead](assets/module-14/overhead-amortization.svg)

Continuous batching does not mean “wait for the largest possible batch.” It means form a useful eligible set repeatedly, subject to latency, token, sequence, and memory constraints.

## 11. How the ideas fit together in vLLM

| Strategy | Admission point | Completion behavior |
| --- | --- | --- |
| Static batching | One fixed cohort before execution | Finished slots stay with the cohort |
| Dynamic batching | A new batch boundary after an admission window | New arrivals wait for a later boundary |
| Continuous batching | Eligible engine iterations | Finished requests leave and waiting requests may enter |

Continuous batching and paged KV-cache management solve different problems. Continuous batching controls when requests share execution. Paged allocation controls how request state is placed in memory. Together they allow a server to keep work flowing while using GPU memory more flexibly.

Current vLLM configuration names include `max_num_seqs` for a sequence limit and `max_num_batched_tokens` for the per-iteration token budget. The scheduler reference also documents related settings such as `max_num_scheduled_tokens` and prefill admission intervals. These are version-sensitive engine settings, so check the documentation for the vLLM release you deploy rather than assuming a value from an older tutorial.

## 12. Knowledge check

1. A request finishes after two decode iterations while another needs ten. What can continuous batching do?

   - Admit a waiting request into the available capacity at a later iteration.
   - Force every request to finish simultaneously.
   - Remove KV caching.

2. Why can batching multiple decode rows improve total throughput?

   - It reduces the number of model parameters.
   - It exposes more parallel work and amortizes fixed GPU overhead.
   - It eliminates attention computation.

3. Why is there a practical limit on concurrent requests?

   - KV-cache memory, compute time, workspace, and latency requirements are limited.
   - Only one thread can generate a token.
   - Model weights change for each request.

4. What does chunked prefill help balance?

   - Long prompt work against decode latency for requests already in flight.
   - Tokenization against vocabulary size.
   - Model weights against parameter count.

<details>
<summary>Check the answers</summary>

The answers are 1a, 2b, 3a, and 4a. The key is that scheduling flexibility, memory capacity, and compute efficiency are related but distinct constraints.
</details>

## Mental model

Static batching fixes a cohort. Dynamic batching chooses a cohort at a batch boundary. Continuous batching revisits the cohort after each useful generation step. The best batch is the largest eligible set that fits the token, sequence, KV-cache, workspace, and latency budgets at that moment.

### Further reading

- [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu)
- [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)
- [vLLM PagedAttention design](https://docs.vllm.ai/en/latest/design/paged_attention/)
- [vLLM scheduler configuration](https://docs.vllm.ai/en/latest/api/vllm/config/scheduler/)
