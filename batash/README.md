# Batash

Batash is a tiny, CPU-only vLLM-shaped engine for learning. The name is a
small nod to airflow: requests move through a shared execution loop while
their KV-cache blocks are placed wherever the pool has room.

It is deliberately model-free. There is no PyTorch, GPU, tokenizer, or model
download. Fake output IDs make the control plane visible first; later modules
can add real model execution without hiding the scheduler and cache behavior.
The current cache contains block metadata, not tensor values; the future
tensor-backed version will add K/V pools indexed by physical block, head, and
slot.

## What is included

- `engine.py` — request state and the `schedule → execute → update` loop from
  module 18;
- `cache.py` — logical-to-physical block tables, prefix reuse, reference
  counts, eviction, and release from modules 19–20; and
- `continuous.py` — waiting/running queues, arrivals, pending-token
  accounting, token budgets, KV capacity, and continuous batching from module
  21; and
- `__main__.py` — a runnable two-request demonstration.

## Run it

From the repository root:

```bash
python -m batash
```

Or inspect it from Python:

```python
from batash import BatashEngine

engine = BatashEngine(token_budget=6, num_blocks=8, block_size=4)
engine.add_request("A", [10, 11, 12, 13, 20], max_output=3)
for step in engine.run():
    print(step)
```

## Learning map

| Batash concept | Notebook idea |
| --- | --- |
| `BatashEngine.step()` | schedule, execute, update |
| `PagedKVCache.block_tables` | logical → physical mapping |
| `PagedKVCache.signatures` | completed-prefix reuse |
| `ref_counts` and `available` | sharing, release, eviction |
| `preempt()` / `resume()` | retain token history, rebuild KV metadata |
| `ContinuousBatchScheduler` | admit and finish requests across changing batches |

## Continuous batching

```python
from batash import ContinuousBatchScheduler, Request

scheduler = ContinuousBatchScheduler(token_budget=6, num_blocks=4)
scheduler.add_request(Request("A", [10, 11, 12, 13, 14], max_output=3, arrival=1))
plan, completed = scheduler.step(current_time=1)
print(plan, completed)
```

The scheduler and basic engine now share one `Request` type. It keeps
`known`, `computed`, and `pending` counts separate. A generated token becomes
known immediately, then becomes computed on the next decode step. The batch
can therefore change every iteration while KV blocks remain allocated until a
request completes.

## Enable it inside the engine

The engine keeps the simple Module 18 scheduler by default. Turn on Module 21
behavior explicitly when creating it:

```python
engine = BatashEngine(
    token_budget=6,
    num_blocks=4,
    continuous_batching=True,
    max_num_seqs=3,
)
engine.add_request("A", [10, 11, 12, 13, 14], max_output=3, arrival=1)
```

With `continuous_batching=False`, `BatashEngine` remains the basic single-loop
teaching implementation.

This is an educational control-plane simulator, not a replacement for vLLM.
