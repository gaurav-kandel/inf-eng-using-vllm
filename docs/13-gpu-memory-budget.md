# Module 13 — GPU Memory Budget: Weights, KV Cache, and Peaks

An LLM can have 6 GiB of weights and still fail on a 16 GiB GPU. The missing idea is that **weights are only the floor**: serving also needs KV cache, temporary tensors, kernel workspaces, and runtime headroom.

This chapter builds a complete inference-memory budget, then turns PyTorch's CUDA counters into a practical OOM investigation.

## Learning objectives

By the end, you will be able to:

- estimate weight and KV-cache storage;
- explain why concurrency changes memory pressure even when weights do not;
- measure peak allocated memory instead of trusting an end-of-run snapshot;
- distinguish allocated, reserved, free, and externally used GPU memory; and
- diagnose capacity, peak-allocation, and fragmentation failures separately.

## 1. Budget the whole device

For a single-GPU inference process, start with:

\[
M_{\text{required}} \approx
M_{\text{weights}} + M_{\text{KV}} + M_{\text{temporary}} + M_{\text{runtime}}
\]

The total must leave some headroom below the memory available to the process.

![Illustrative 16 GiB inference-memory budget](assets/module-13/memory-budget.svg)

*This is an illustrative budget, not a promise about a particular model or vLLM release. Inspect the actual device and process.*

> **Pause and predict:** If the request count doubles while every request has the same sequence length, which region grows? Which stays fixed?

## 2. Weights set the memory floor

For \(P\) parameters stored at \(q\) bits per parameter, the ideal storage is:

\[
M_{\text{weights}} = P \times \frac{q}{8}
\]

For 3 billion FP16 parameters:

\[
3 \times 10^9 \times 2\ \text{bytes} = 6\ \text{GB} \approx 5.59\ \text{GiB}
\]

| Model size | Ideal FP16 | Ideal INT8 | Ideal INT4 |
|---:|---:|---:|---:|
| 0.5B | 0.93 GiB | 0.47 GiB | 0.23 GiB |
| 3B | 5.59 GiB | 2.79 GiB | 1.40 GiB |
| 7B | 13.04 GiB | 6.52 GiB | 3.26 GiB |
| 13B | 24.21 GiB | 12.11 GiB | 6.05 GiB |

These are lower-bound storage calculations. Quantized checkpoints can also contain scales, zero points, packing metadata, and parameters retained at higher precision. Loading can briefly need additional staging memory.

```python
def weight_gib(parameters_billions: float, bits_per_parameter: int) -> float:
    bytes_used = parameters_billions * 1e9 * bits_per_parameter / 8
    return bytes_used / 2**30

print(f"3B FP16: {weight_gib(3, 16):.2f} GiB")
```

Once loaded, weights normally remain resident for every prefill and decode step. They do not disappear after the first token.

## 3. KV cache scales with live tokens

For a standard decoder cache, a useful logical-storage estimate is:

\[
M_{\text{KV}} = 2 L B T H_{KV} D_{head} b
\]

where the factor 2 represents keys and values, \(L\) is layer count, \(B\) is concurrent sequences, \(T\) is cached tokens per sequence, and \(b\) is bytes per cache element.

For 32 layers, 8 KV heads, head dimension 128, and FP16:

\[
2 \times 32 \times 8 \times 128 \times 2 = 131{,}072\ \text{bytes/token}
\]

That is 128 KiB per cached token across all layers. Eight requests at 4,096 cached tokens each need 4 GiB of logical KV storage. Sixteen such requests need 8 GiB.

![Fixed weights compared with request-scaled KV cache](assets/module-13/weight-vs-kv.svg)

```python
def kv_cache_gib(
    layers: int,
    requests: int,
    tokens_per_request: int,
    kv_heads: int,
    head_dim: int,
    bytes_per_element: int = 2,
) -> float:
    total = (
        2 * layers * requests * tokens_per_request
        * kv_heads * head_dim * bytes_per_element
    )
    return total / 2**30

print(kv_cache_gib(32, 8, 4096, 8, 128))  # 4.0 GiB
```

This estimates logical cache contents. A serving engine can allocate a block pool up front; new tokens then consume blocks inside that pool rather than extending one tensor per token. Padding, block granularity, sliding windows, cache dtype, and hybrid attention can change physical capacity.

## 4. Temporary tensors create the peak

Consider an MLP projection from hidden size 768 to 3,072 with batch 8 and sequence length 1,024:

\[
X: [8,1024,768] \quad\rightarrow\quad Y: [8,1024,3072]
\]

In FP16, \(X\) occupies 12 MiB and \(Y\) occupies 48 MiB. A real forward pass can also hold Q/K/V projections, attention intermediates, residuals, normalization outputs, and kernel workspaces.

`torch.inference_mode()` removes autograd bookkeeping; it does **not** remove the tensors needed to compute the forward pass.

![A transient allocation makes peak memory larger than the final snapshot](assets/module-13/activation-peak.svg)

The allocation that fails is the one requested at the high-water mark. Measuring only after the forward pass can hide that peak.

## 5. Read PyTorch memory counters correctly

PyTorch's CUDA caching allocator reuses device memory to avoid repeated synchronization-heavy allocations:

- `memory_allocated()` counts memory occupied by live PyTorch tensors.
- `memory_reserved()` counts memory currently managed by PyTorch's caching allocator.
- `reserved - allocated` is allocator-managed space not occupied by live tensors.
- device free memory must also account for the CUDA context, libraries, and other processes.

![Relationship between allocated, reserved, and device-visible memory](assets/module-13/allocator-states.svg)

Deleting the last Python reference can release a tensor's block for allocator reuse while the process still owns the reserved segment. Therefore `nvidia-smi`, allocated memory, and reserved memory can all show different values without contradicting one another.

`torch.cuda.empty_cache()` releases *unused cached blocks* for other GPU applications. It cannot free live tensors and does not increase the memory available to PyTorch for those live allocations.

```python
def cuda_memory_report() -> dict[str, float]:
    if not torch.cuda.is_available():
        return {"cuda_available": 0.0}

    free, total = torch.cuda.mem_get_info()
    gib = 2**30
    return {
        "allocated_gib": torch.cuda.memory_allocated() / gib,
        "reserved_gib": torch.cuda.memory_reserved() / gib,
        "device_free_gib": free / gib,
        "device_total_gib": total / gib,
    }
```

## 6. Fragmentation is not the same as insufficient capacity

An OOM can have different causes:

1. **Capacity:** the live working set is larger than the device.
2. **Transient peak:** the steady state fits, but one operation needs a large temporary allocation.
3. **Fragmentation:** allocator free space exists, but not in a form that can satisfy the requested block.
4. **External pressure:** another process or a non-PyTorch allocation consumed device memory.

![Fragmented free blocks may not satisfy one large request](assets/module-13/fragmentation.svg)

Do not label every gap between reserved and allocated memory “fragmentation.” Cached unused blocks may be immediately reusable. Inspect allocator statistics or a memory snapshot before making that diagnosis.

## 7. Build a budget before loading

Suppose an illustrative 16 GiB GPU must serve a 3B FP16 model:

| Component | Estimate |
|---|---:|
| Ideal weight storage | 5.59 GiB |
| KV cache | 4.00 GiB |
| Temporary peak allowance | 1.50 GiB |
| Runtime allowance | 1.00 GiB |
| **Estimated requirement** | **12.09 GiB** |
| **Remaining headroom** | **3.91 GiB** |

```python
def memory_budget_gib(
    parameters_billions: float,
    weight_bits: int,
    kv_gib: float,
    temporary_gib: float,
    runtime_gib: float,
    capacity_gib: float,
) -> dict[str, float | bool]:
    weights = weight_gib(parameters_billions, weight_bits)
    required = weights + kv_gib + temporary_gib + runtime_gib
    return {
        "weights_gib": weights,
        "required_gib": required,
        "headroom_gib": capacity_gib - required,
        "fits_estimate": required <= capacity_gib,
    }
```

Treat this as a planning model. Confirm it with real peak measurements under representative batch sizes, prompt lengths, generation lengths, and concurrency.

## 8. Lab 1 — Allocated versus reserved

Run this on CUDA. On a CPU-only machine it prints a skip message without failing the notebook.

```python
import gc
import torch

def mib(value: int) -> float:
    return value / 2**20

def show_allocator(label: str) -> None:
    print(
        f"{label:>18} | "
        f"allocated={mib(torch.cuda.memory_allocated()):8.1f} MiB | "
        f"reserved={mib(torch.cuda.memory_reserved()):8.1f} MiB"
    )

if torch.cuda.is_available():
    gc.collect()
    torch.cuda.empty_cache()
    show_allocator("baseline")

    first = torch.empty(64 * 2**20, dtype=torch.float32, device="cuda")
    second = torch.empty(64 * 2**20, dtype=torch.float32, device="cuda")
    show_allocator("two tensors")

    del first, second
    torch.cuda.synchronize()
    show_allocator("after delete")

    torch.cuda.empty_cache()
    show_allocator("after empty_cache")
else:
    print("CUDA unavailable; allocator experiment skipped.")
```

Each tensor contains 64 million FP32 values, about 256 MiB. After deletion, allocated memory should fall; reserved memory may remain available for reuse until `empty_cache()` releases unused cached blocks.

## 9. Lab 2 — Measure a forward-pass peak

The key sequence is: warm up, synchronize, record a baseline, reset peak statistics, run the operation, synchronize again, and read the peak.

```python
class SimpleMLP(torch.nn.Module):
    def __init__(self, hidden_size: int = 768, expansion: int = 4):
        super().__init__()
        expanded = hidden_size * expansion
        self.up = torch.nn.Linear(hidden_size, expanded, bias=False)
        self.down = torch.nn.Linear(expanded, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(torch.nn.functional.gelu(self.up(x)))

def measure_peak(sequence_length: int, batch_size: int = 8) -> float:
    if not torch.cuda.is_available():
        raise RuntimeError("This measurement requires a CUDA device.")

    device = torch.device("cuda")
    model = SimpleMLP().to(device=device, dtype=torch.float16).eval()
    x = torch.randn(
        batch_size, sequence_length, 768,
        device=device, dtype=torch.float16,
    )

    with torch.inference_mode():
        _ = model(x)  # warm up libraries and kernels
    torch.cuda.synchronize()

    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        y = model(x)
    torch.cuda.synchronize()

    peak_increment = torch.cuda.max_memory_allocated() - baseline
    del y, x, model
    return peak_increment / 2**20

if torch.cuda.is_available():
    for length in (128, 512, 1024, 2048):
        print(length, f"{measure_peak(length):.1f} MiB above baseline")
else:
    print("CUDA unavailable; peak-memory experiment skipped.")
```

Do not treat the returned values as universal benchmarks. Kernel selection, PyTorch version, GPU architecture, and allocator state can all affect the peak.

## 10. Lab 3 — Inspect allocator health

`memory_stats()` provides diagnostic counters. Their availability and meaning can depend on the allocator backend, so use `.get()` and report the backend before drawing conclusions.

```python
def fragmentation_report() -> dict[str, float | str]:
    if not torch.cuda.is_available():
        return {"status": "CUDA unavailable"}

    stats = torch.cuda.memory_stats()
    gib = 2**30
    return {
        "backend": torch.cuda.get_allocator_backend(),
        "allocated_gib": torch.cuda.memory_allocated() / gib,
        "reserved_gib": torch.cuda.memory_reserved() / gib,
        "inactive_split_gib": (
            stats.get("inactive_split_bytes.all.current", 0) / gib
        ),
    }

print(fragmentation_report())
```

For a difficult case, capture a PyTorch allocator snapshot and inspect the allocation history. Also compare with device-level free memory to find allocations outside PyTorch.

## 11. Translate the budget to vLLM

Current vLLM exposes two related controls:

- `gpu_memory_utilization` limits the fraction of device memory used by the model executor for that vLLM instance.
- `kv_cache_memory_bytes` sets an explicit per-GPU KV-cache size; when set, it takes precedence over utilization-based KV sizing.

```bash
vllm serve MODEL_NAME --gpu-memory-utilization 0.85
```

```bash
vllm serve MODEL_NAME --kv-cache-memory-bytes 4G
```

Defaults and sizing implementations can change between vLLM versions and platforms. Check the documentation for the installed version, and leave room for co-located processes or allocations that the engine cannot observe.

## 12. Diagnose an OOM systematically

![Decision flow for diagnosing a CUDA out-of-memory error](assets/module-13/oom-diagnostic-flow.svg)

Use the failure message together with measurements:

1. Record device model, total/free memory, framework versions, dtype, request count, and token lengths.
2. Estimate weights and logical KV storage.
3. Reproduce with one request and shorter sequences.
4. Measure peak allocated and peak reserved memory around the failing operation.
5. Compare PyTorch counters with device-level free memory.
6. Inspect allocator statistics or a snapshot only if the evidence points to fragmentation.
7. Change one variable, rerun, and record the observation.

| Change | Observation | Likely lesson |
|---|---|---|
| Reduce concurrent requests | OOM disappears | KV capacity or batched-token peak dominates |
| Shorten prompts/context | OOM disappears | Live-token KV demand dominates |
| Quantize weights | Headroom increases | Weight floor was too high |
| Smaller prefill batch | Peak falls | Temporary activations/workspaces dominate |
| Restart process | Only temporary relief | Investigate retained references, cache growth, or fragmentation |

## Knowledge check

<details>
<summary>Why can a 7B FP16 model fail on a 16 GiB GPU even though 7 × 2 = 14 GB?</summary>

The ideal weights alone are about 13.04 GiB, leaving little room for KV cache, temporary allocations, runtime state, and headroom. Decimal GB and binary GiB also differ.
</details>

<details>
<summary>Why is reserved memory often larger than allocated memory?</summary>

PyTorch's caching allocator retains reusable device blocks. Reserved memory includes both live tensor storage and allocator-managed unused space.
</details>

<details>
<summary>What should you measure before blaming fragmentation?</summary>

Measure the live and peak working set, device-level free memory, and allocator statistics. A large reserved-minus-allocated gap alone is not proof of fragmentation.
</details>

## Mental model

**Weights set the floor. Live tokens fill the KV pool. Operations create transient peaks. The runtime and allocator need headroom.** Budget all four, then measure the peak under the workload you intend to serve.

## References

- [PyTorch CUDA memory management](https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management)
- [PyTorch `max_memory_allocated`](https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory.max_memory_allocated.html)
- [vLLM cache configuration](https://docs.vllm.ai/en/stable/api/vllm/config/cache/)
