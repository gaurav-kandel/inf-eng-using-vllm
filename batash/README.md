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

This is an educational control-plane simulator, not a replacement for vLLM.
