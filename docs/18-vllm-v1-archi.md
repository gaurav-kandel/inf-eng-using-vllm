# Module 18 — vLLM V1 Architecture: Engine, Scheduler, Workers, and Model Runner

Module 17 explained why a serving engine is useful. This chapter follows one request through a simplified vLLM V1 path and separates the responsibilities of the API server, engine core, scheduler, KV-cache manager, GPU worker, and model runner.

The repeated control loop is:

$$
\boxed{\text{Schedule} \rightarrow \text{Execute} \rightarrow \text{Update}}
$$

## Learning objectives

- identify which work is controlled by CPU-side processes and which work runs on the GPU;
- explain the handoff from scheduler output to model execution;
- trace prefill, decode, cache allocation, and output updates; and
- simulate a miniature engine loop with CPU-only Python.

## 1. The architecture at a glance

![Simplified vLLM V1 request path](assets/module-18/vllm-v1-request-path.svg)

| Component | Main responsibility |
|---|---|
| API server / frontend | Receive requests, validate inputs, prepare tokens, stream outputs |
| Engine core | Coordinate request state and the inference loop |
| Scheduler | Choose requests and token positions for the next iteration |
| KV-cache manager | Allocate, track, and release cache blocks |
| GPU worker | Initialize and manage GPU execution resources |
| Model runner | Prepare model inputs, invoke the model, and return outputs |

The scheduler decides what work should run. The model runner turns that decision into tensors and model execution.

## 2. CPU control and GPU computation

Most orchestration is CPU-side software:

- request parsing and tokenization;
- waiting and running queues;
- scheduling decisions;
- logical-to-physical cache bookkeeping; and
- request lifecycle updates.

The GPU holds model weights and performs the Transformer computation: projections, attention, MLP layers, and many cache reads and writes. A GPU worker is a CPU process that manages a GPU; it is not a scheduler running inside a CUDA core.

![CPU control prepares work that the GPU worker executes](assets/module-18/cpu-gpu-boundary.svg)

The exact process count depends on the deployment. A single-GPU online setup commonly has an API frontend, an engine-core process, and a GPU-worker process, but the architecture can vary by version and configuration.

## 3. Trace Request A

Assume:

- prompt: Explain GPUs;
- simplified prompt length: 5 tokens;
- maximum output: 3 tokens;
- one GPU with enough available cache.

### Step A — API server

The frontend receives a request such as:

~~~json
{
  "model": "my-small-model",
  "prompt": "Explain GPUs",
  "max_tokens": 3
}
~~~

It validates the request and prepares an internal representation:

~~~text
request_id: A
prompt_token_ids: [101, 205, 17, 44, 90]
prompt_length: 5
requested_output_tokens: 3
~~~

The IDs are illustrative. The API server handles communication and input preparation; it does not choose CUDA thread geometry or execute the Transformer.

### Step B — engine core

The engine core tracks request state:

~~~text
waiting:
  A
running:
  none
~~~

It asks the scheduler for the next runnable work and later applies the model runner's results to request state.

### Step C — scheduler

The scheduler considers token work, limits, and cache availability. If the iteration budget is 8 and Request A needs 5 prompt positions, the request fits:

$$
5\text{ scheduled positions} + 3\text{ unused positions} = 8
$$

This is an admission and token-scheduling decision. It is not yet a matrix multiplication.

### Step D — KV-cache manager

If one cache block holds four token positions, five prompt tokens need:

$$
\left\lceil\frac{5}{4}\right\rceil=2\text{ blocks}
$$

The manager might map logical block 0 to physical block 7 and logical block 1 to physical block 19. Those IDs are illustrative. The manager records where K/V data belongs; GPU kernels calculate and access the K/V values.

### Step E — GPU worker and model runner

The worker initializes the device and coordinates execution. The model runner prepares token IDs, positions, sequence metadata, and cache mappings, then invokes the supported model and attention kernels.

For a hidden size of 768, 12 attention heads, and five prompt tokens, useful teaching shapes are:

$$
\text{input IDs}: [1,5]
$$

$$
\text{hidden states}: [1,5,768]
$$

$$
Q,K,V: [1,12,5,64]
$$

The model still performs familiar operations:

$$
Q=XW_Q,\quad K=XW_K,\quad V=XW_V
$$

The runner executes them for the batch selected by the scheduler and the cache locations selected by the cache manager.

## 4. State after execution

The prefill forward pass predicts the first output token. The engine then updates state:

~~~text
before:
  prompt tokens: 5
  computed prompt positions: 0
  generated tokens: 0

after prefill:
  prompt tokens: 5
  computed prompt positions: 5
  generated tokens: 1
~~~

The first generated token has been selected. Its own K/V states are normally computed by the next decode forward pass, when that token is fed back into the model.

## 5. One complete request timeline

For five prompt tokens and three output tokens:

| Iteration | Scheduled work | GPU computation | Result |
|---:|---|---|---|
| 1 | 5 prompt positions | Prefill tokens 0–4 | Select output token 1 |
| 2 | 1 new position | Decode token 1 with cached prompt | Select output token 2 |
| 3 | 1 new position | Decode token 2 with cached state | Select output token 3 |

The engine can stop after selecting the third output token. It does not need another pass merely to compute a K/V state for a token that will not be used.

![The engine repeats schedule, execute, and update](assets/module-18/schedule-execute-update.svg)

## 6. Mixed requests in one iteration

Suppose Request A needs one decode position and Request B needs six prompt positions. With a token budget of 8:

$$
1+6=7\text{ scheduled positions}
$$

Both requests can participate in one iteration even though their context lengths and attention requirements differ. Sequence metadata tells the attention backend which cached positions belong to which request. The seven positions are not treated as one continuous sentence.

The model runner builds a combined execution workload while preserving each sequence's positions and cache mapping.

## 7. Asynchronous CPU and GPU work

The simple mental model is:

~~~text
CPU schedules → GPU executes → CPU updates → repeat
~~~

CUDA launches are asynchronous, and supported serving configurations can overlap some CPU preparation for later work with GPU execution of current work. The exact overlap depends on dependencies and engine configuration.

If GPU execution takes 2 ms and CPU scheduling takes a comparable amount of time, avoiding unnecessary gaps can improve utilization. Treat this as a pipeline question: measure where time is spent before assuming overlap will help.

## 8. Miniature engine loop

This CPU-only lab omits real KV allocation, sampling, preemption, asynchronous execution, and model computation. It shows the control flow.

~~~python
from dataclasses import dataclass, field


@dataclass
class Request:
    name: str
    prompt_len: int
    max_output: int
    computed: int = 0
    generated: list[int] = field(default_factory=list)

    @property
    def total_known_tokens(self) -> int:
        return self.prompt_len + len(self.generated)

    @property
    def finished(self) -> bool:
        return len(self.generated) >= self.max_output


def schedule(requests: list[Request], token_budget: int) -> dict[str, int]:
    plan = {}
    remaining = token_budget
    for request in requests:
        if request.finished or remaining == 0:
            continue
        needed = request.total_known_tokens - request.computed
        count = min(needed, remaining)
        if count:
            plan[request.name] = count
            remaining -= count
    return plan


def execute(plan: dict[str, int], requests: dict[str, Request]) -> dict[str, int]:
    outputs = {}
    for name, count in plan.items():
        request = requests[name]
        request.computed += count
        if request.computed == request.total_known_tokens and not request.finished:
            token_id = 1000 + len(request.generated)
            request.generated.append(token_id)
            outputs[name] = token_id
    return outputs


requests = {
    "A": Request("A", prompt_len=5, max_output=3),
    "B": Request("B", prompt_len=3, max_output=2),
}

for iteration in range(1, 8):
    plan = schedule(list(requests.values()), token_budget=6)
    if not plan:
        break
    outputs = execute(plan, requests)
    print(iteration, "plan=", plan, "outputs=", outputs)
~~~

Observe that the scheduler selects known-but-uncomputed positions, the mock runner advances computed positions, and a fake output token becomes known when a request reaches the end of its current context. Real vLLM adds cache capacity, sampling results, stop conditions, and model-specific execution state.

## 9. Where to read the real source

File locations and APIs evolve, so pin a vLLM release before doing source-level debugging. The current repository organizes the main V1 responsibilities around files such as:

| Area | Source location | Reading question |
|---|---|---|
| Engine core | vllm/v1/engine/core.py | Where is the execution loop coordinated? |
| Scheduler | vllm/v1/core/sched/scheduler.py | How are waiting and running requests selected? |
| KV cache | vllm/v1/core/kv_cache_manager.py | How are blocks allocated and released? |
| GPU worker | vllm/v1/worker/gpu_worker.py | How is device execution initialized? |
| Model runner | vllm/v1/worker/gpu_model_runner.py | How does scheduled work become model input? |

Ask three questions while reading:

1. Where does the engine request the next scheduling decision?
2. Where does scheduled work become model execution?
3. Where do model outputs update request state?

## 10. Parallel hardware note

With one GPU, the conceptual path is one engine core to one GPU worker to one device. Tensor parallelism uses multiple workers and partitions one model across devices; data parallelism uses independent replicas. Neither approach should be assumed to fit every model or configuration.

## Knowledge check

<details><summary>Who chooses which token positions run next?</summary>

The scheduler.
</details>

<details><summary>Who manages logical-to-physical KV-cache block assignments?</summary>

The KV-cache manager.
</details>

<details><summary>What is the difference between a GPU worker and a model runner?</summary>

The worker manages GPU execution resources; the runner prepares and executes model work.
</details>

<details><summary>What does the next ordinary decode pass process after prefill?</summary>

The newly selected token, using cached prior K/V states.
</details>

## Mental model

**The API accepts the request. The engine coordinates state. The scheduler chooses token work. The cache manager maps storage. The worker and runner execute the chosen work.**

## References

- [vLLM architecture overview](https://docs.vllm.ai/en/latest/design/arch_overview/)
- [vLLM V1 source tree](https://github.com/vllm-project/vllm/tree/main/vllm/v1)
- [vLLM PagedAttention design](https://docs.vllm.ai/en/latest/design/paged_attention/)
- [vLLM optimization configuration](https://docs.vllm.ai/en/stable/configuration/optimization/)
