# Module 17 — Introduction to vLLM: Why Serving Needs an Engine

PyTorch can execute a Transformer, and Transformers can load weights and generate text. vLLM builds a serving engine around model execution: it schedules requests, manages KV cache, batches work, and exposes serving interfaces.

The model's learned computation usually remains the same. The engine changes how inference work is organized on the GPU. Backend and precision differences can still cause small numerical variation.

## Learning objectives

- distinguish a model framework from a serving engine;
- explain continuous batching and block-based KV-cache management;
- trace a request through a simplified vLLM architecture; and
- implement a small CPU scheduler under a token budget.

## 1. What vLLM adds

![Simplified vLLM request path from API server through engine and GPU worker](assets/module-17/vllm.png)

*The scheduler and KV-cache manager coordinate work inside the engine core. Process boundaries and exact implementation details vary by vLLM version and deployment.*

PyTorch supplies tensor operations and GPU execution. Transformers provides model implementations, weights integration, and generation utilities. vLLM combines model execution with serving-oriented scheduling, cache management, and optimized execution. These tools can be used together.

For one request, a direct generation loop is enough:

~~~python
prompt_ids = tokenizer(text, return_tensors="pt").input_ids
outputs = model(prompt_ids, use_cache=True)  # prefill
cache = outputs.past_key_values
next_token = outputs.logits[:, -1:, :].argmax(dim=-1)

for _ in range(100):
    outputs = model(next_token, past_key_values=cache, use_cache=True)
    cache = outputs.past_key_values
    next_token = outputs.logits[:, -1:, :].argmax(dim=-1)
~~~

The challenge appears when many users arrive with different prompt lengths, output lengths, and arrival times.

## 2. Why fixed execution leaves gaps

Suppose four requests need 10, 100, 30, and 200 output tokens. A sequential server makes later users wait for earlier users. A fixed batch improves parallel work, but the requests still finish at different times. If the cohort waits for the 200-token request, completed slots cannot immediately admit new work.

These are scheduling and memory-management problems. The Transformer operations still compute the same attention and MLP functions.

## 3. Continuous batching

Continuous batching updates the active set between model iterations. Completed requests leave, and waiting requests may enter:

| Iteration | Active requests | Event |
|---:|---|---|
| 1 | A, B | Initial requests run |
| 2 | A, B, C | C joins |
| 3 | A, C | B finishes |
| 4 | A, C, D | D joins |
| 5 | C, D | A finishes |

![Continuous batching admits new work as requests complete](assets/module-17/continuous-batching.svg)

This can keep the GPU supplied with useful work. It does not guarantee lower latency: larger iterations can increase the delay between tokens for each active request. A scheduler balances throughput, TTFT, inter-token latency, and memory capacity.

## 4. Block-based KV-cache management

For a request with 10 cached tokens and a block size of 4:

$$
\left\lceil\frac{10}{4}\right\rceil=3\text{ blocks}
$$

The final block has two unused positions. Logical token order does not require physical blocks to be adjacent in GPU memory. A block table maps each request's logical cache blocks to physical blocks.

![Logical KV blocks map to nonadjacent physical GPU blocks](assets/module-17/paged-kv-cache.svg)

This avoids reserving one maximum-length contiguous cache region for every request. Physical blocks can be reused when requests finish, subject to cache-sharing and retention behavior. The block identifiers in the diagram are illustrative.

## 5. A simplified serving architecture

| Component | Responsibility |
|---|---|
| API server / frontend | Accept requests, validate inputs, prepare tokens, stream outputs |
| Engine core | Maintain request state and coordinate scheduling |
| Scheduler | Choose request tokens for the next iteration within configured limits |
| KV-cache manager | Allocate and track cache blocks |
| GPU worker / model runner | Prepare inputs, execute kernels, return token results |

The exact process layout depends on the vLLM version and deployment configuration. The request path is:

1. The frontend receives a request such as a prompt with a maximum output length.
2. The scheduler selects prompt and decode work for the next iteration.
3. The KV-cache manager confirms that the selected work has available blocks.
4. The model runner prepares token IDs, positions, sequence metadata, and cache mappings.
5. GPU kernels execute the Transformer and return next-token information.
6. The engine updates request state, streams output, and releases reusable blocks when a request finishes.

## 6. Mix prefill and decode work

Two active requests each need one decode token. A new request has 100 prompt tokens. With an educational token budget of 32:

$$
1\text{ decode}+1\text{ decode}+30\text{ prefill}=32
$$

The new prompt is processed in chunks across iterations. This keeps existing decode work progressing while the long prompt advances.

![Decode requests share an iteration with a prompt chunk](assets/module-17/mixed-scheduling.svg)

Real scheduling also checks KV capacity, sequence limits, waiting and running queues, prefix-cache state, and policy decisions. If cache capacity is unavailable, work may wait or be handled through a supported preemption or recomputation path.

## 7. Follow a small request example

Assume request A has a 100-token prompt and wants three output tokens. Request B has a 50-token prompt and wants two:

| Step | Scheduled work | Result |
|---:|---|---|
| 1 | A prefill, 100 tokens | A produces token 1 |
| 2 | A decode, 1; B prefill, 50 | A token 2; B token 1 |
| 3 | A decode, 1; B decode, 1 | A token 3; B token 2 |
| 4 | Both complete | Request state and blocks can be reused |

This is an illustrative schedule. Actual admission depends on token budgets, cache availability, arrival order, and policy. The important point is that the engine can batch compatible next-token work and update the active set as requests finish.

## 8. Other optimizations

- **Chunked prefill** splits long prompts into smaller scheduled pieces when supported and enabled.
- **Automatic prefix caching** can reuse matching prefix KV blocks when cache keys and policy permit.
- **Optimized kernels and graph execution** can reduce execution overhead on supported configurations.

Feature availability and defaults vary by vLLM version, model, backend, and GPU. Check documentation for the installed release.

## 9. Miniature token-budget scheduler

This CPU lab models scheduling arithmetic only. It does not model GPU memory, preemption, or Transformer execution.

~~~python
from dataclasses import dataclass


@dataclass
class Request:
    name: str
    remaining_prompt: int
    remaining_output: int


def schedule_step(requests: list[Request], token_budget: int):
    scheduled = {}
    remaining = token_budget

    # Serve active decode work first.
    for request in requests:
        if remaining == 0:
            break
        if request.remaining_prompt == 0 and request.remaining_output > 0:
            scheduled[request.name] = ("decode", 1)
            remaining -= 1

    # Use the remaining budget for prompt chunks.
    for request in requests:
        if remaining == 0:
            break
        if request.remaining_prompt > 0:
            count = min(request.remaining_prompt, remaining)
            scheduled[request.name] = ("prefill", count)
            remaining -= count

    return scheduled


requests = [
    Request("A", remaining_prompt=0, remaining_output=3),
    Request("B", remaining_prompt=0, remaining_output=2),
    Request("C", remaining_prompt=100, remaining_output=3),
]
plan = schedule_step(requests, token_budget=32)
print("Scheduled work:", plan)
print("Scheduled token positions:", sum(count for _, count in plan.values()))
~~~

The plan gives one decode token each to A and B, then 30 prompt tokens to C. The total is 32 token positions. Change the budget to 8 and predict the new prompt chunk before running the notebook.

## 10. NVIDIA T4 considerations

The T4 has compute capability 7.5, which is listed in vLLM's CUDA installation requirements. Actual model fit and feature support also depend on VRAM, driver and CUDA/PyTorch compatibility, and available kernels. Start with a small supported model and verify the installed version before relying on specific features.

## 11. Direct generation and a serving engine

| Concern | Direct generate workflow | Serving engine such as vLLM |
|---|---|---|
| Model execution | Runs a supported Transformer | Runs supported model execution |
| Multiple clients | Application coordinates requests | Request scheduling is part of the engine |
| Batching | Often formed by the caller | Iteration-level scheduling can change active requests |
| KV cache | Framework/model cache APIs | Serving-oriented cache allocation and tracking |
| HTTP serving | Requires an application layer | Serving interfaces are provided |

This compares a straightforward direct-generation workflow with a serving engine. Transformers also supports advanced inference features and can be integrated into serving systems.

## Knowledge check

<details>
<summary>Does vLLM replace the Transformer model?</summary>

No. It organizes model execution and serving. Compatible weights and inputs target equivalent model computation, with possible numerical variation across backends and precision.
</details>

<details>
<summary>How many blocks hold 10 tokens with block size 4?</summary>

Three blocks; the last has two free positions.
</details>

<details>
<summary>Two decode tokens use a budget of 32. How much remains for prefill?</summary>

Thirty token positions.
</details>

## Mental model

**The model computes the next token. The serving engine decides whose tokens run, where their cache lives, and how the GPU stays supplied with work.**

## References

- [vLLM architecture](https://docs.vllm.ai/en/latest/architecture/)
- [vLLM PagedAttention design](https://docs.vllm.ai/en/latest/design/paged_attention/)
- [PagedAttention paper](https://arxiv.org/abs/2309.06180)
- [vLLM GPU installation requirements](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/)
