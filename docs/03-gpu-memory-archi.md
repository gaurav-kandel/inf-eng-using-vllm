# Module 03 — GPU Memory Hierarchy: Registers, Shared Memory, Caches, and VRAM

Arithmetic units are only useful when data reaches them. This chapter follows data through the NVIDIA T4 memory hierarchy and connects that movement to GPU throughput, PyTorch memory accounting, and LLM inference.

The central idea is simple:

> **GPU performance depends on both computation and the path that delivers data to computation.**

This is particularly important for LLM inference because generation repeatedly reads large weight matrices and accesses the KV cache.

> **Reference environment:** Lightning AI · NVIDIA T4 · 16 GiB GDDR6 VRAM · one GPU

## Learning objectives

By the end of this chapter, you should be able to:

- describe the roles of registers, shared memory, L1, L2, VRAM, and CPU RAM;
- distinguish memory capacity, bandwidth, and access latency;
- calculate approximate weight traffic and arithmetic intensity;
- interpret PyTorch allocated versus reserved CUDA memory; and
- connect bandwidth, batching, and KV-cache growth to inference throughput.

## 1. A GPU memory hierarchy

Imagine a factory with thousands of very fast workers. The workers need raw materials, and where those materials are stored affects how quickly they can work.

![GPU memory hierarchy from per-thread storage to device VRAM](assets/module-03/memory-hierarchy.svg)

*This is a conceptual hierarchy, not a literal path followed by every access. Shared memory is explicitly managed by kernels; registers and caches have different access rules.*

| Level | Mental model | Scope | Main role |
| --- | --- | --- | --- |
| Registers | Values in one worker's hands | One thread | Immediate working values |
| Shared memory | A workbench shared by nearby workers | One thread block | Explicit data reuse and cooperation |
| L1 cache | Nearby automatic storage | Associated with an SM | Hardware-managed reuse for eligible accesses |
| L2 cache | Shared intermediate storage | GPU-wide | Reduce repeated trips to external memory |
| VRAM | The main GPU warehouse | GPU-wide | Weights, activations, KV cache, and workspace |
| CPU RAM | A separate host warehouse | Host system | Inputs, orchestration, and CPU computation |

Generally, storage closer to computation is faster and smaller. The engineering trade-off is that the fastest levels cannot hold everything.

## 2. What each memory level does

### Registers: per-thread working storage

Suppose one CUDA thread calculates:

```python
a = 10
b = 20
c = a + b
```

Registers are the preferred hardware storage for small values used immediately by that thread. They are not a place to store an entire model.

Each SM has a register file shared among its active threads. The compiler decides how many registers a kernel needs. If each thread consumes too many registers, fewer threads or blocks may fit simultaneously on an SM, which can reduce occupancy.

### Shared memory: cooperation within a block

Imagine 256 threads working on the same matrix tile. They may all need some of the same input values. A kernel can load a tile into **shared memory**, allowing threads in the block to reuse it instead of independently fetching the same values from global memory.

![Threads in one block reuse a shared-memory tile](assets/module-03/shared-memory-tile.svg)

Shared memory is **block-scoped**. It is not a general-purpose region directly shared by every thread across the GPU. This is why tiled matrix multiplication and optimized attention kernels can be effective: nearby threads cooperate on data reuse.

| Shared memory | L1 cache |
| --- | --- |
| Explicitly controlled by the kernel | Primarily managed by hardware |
| Shared within a thread block | Associated with an SM |
| Often used for planned tile reuse | Often benefits repeated eligible accesses |

### L1 cache: nearby automatic storage

L1 is a hardware cache associated with an SM. When a kernel accesses eligible memory, the GPU may retain recently used values in L1 so repeated accesses can be served more quickly.

On Turing, L1 cache and shared memory use a configurable on-chip storage subsystem. They should not be treated as two completely independent, large pools.

### L2 cache: shared across SMs

L2 is shared across the GPU. If one SM reads a region of a weight matrix and another SM later accesses the same region, cache behavior may allow some of that data to be served from L2 rather than GDDR6 memory.

L2 is larger than the L1 associated with one SM but much smaller than the T4's 16 GiB VRAM. It is an intermediate layer that can reduce expensive external-memory traffic.

### VRAM: where large tensors live

The T4's GDDR6 VRAM stores large GPU tensors, including:

- model weights;
- KV-cache tensors;
- activations and intermediate results; and
- temporary kernel workspaces.

All SMs can access device-wide global memory, subject to normal synchronization and memory-access rules. VRAM has much more capacity than on-chip storage, but fetching data from it typically incurs higher latency and consumes limited bandwidth.

## 3. Capacity, bandwidth, and latency

For the T4, NVIDIA describes a 96 KiB unified L1/shared-memory subsystem per SM, configurable between those uses. The device has 16 GiB of GDDR6 and nominal memory bandwidth of about 320 GB/s.

| Property | Question it answers | Example |
| --- | --- | --- |
| Capacity | How much data can fit? | Can model weights and KV cache fit together? |
| Bandwidth | How many bytes can move per second? | How quickly can decoding stream weight data? |
| Latency | How long does an access take to return? | How long does a thread wait for requested data? |

These are different constraints. You can have unused VRAM but still be bandwidth-bound. You can also have powerful Tensor Cores but fail to use them efficiently because data does not arrive quickly enough.

## 4. Worked example: reading model weights

Imagine a 1-billion-parameter model with FP16 weights. At two bytes per parameter:

$$
1{,}000{,}000{,}000\times2
=2{,}000{,}000{,}000\text{ bytes}
\approx2\text{ GB}.
$$

This excludes metadata, buffers, activations, and other allocations.

If a simplified single-token decode step streams those 2 GB from VRAM once, and the T4 sustains its nominal 320 GB/s bandwidth, the idealized transfer time is:

$$
t=\frac{2\text{ GB}}{320\text{ GB/s}}
=0.00625\text{ s}=6.25\text{ ms}.
$$

This is not a measured token latency or a guaranteed lower bound. Real inference may reuse data, perform additional reads and writes, achieve less than peak bandwidth, or overlap computation and transfers.

The lesson is that repeatedly streaming large weights can become a fundamental throughput bottleneck even when the GPU has substantial arithmetic capacity.

## 5. Arithmetic intensity

**Arithmetic intensity** measures how much computation occurs per byte moved:

$$
\text{Arithmetic intensity}
=\frac{\text{FLOPs}}{\text{Bytes transferred}}.
$$

Consider a (4096\times4096) FP16 weight matrix (W). Its visible storage is:

$$
4096^2\times2
=33{,}554{,}432\text{ bytes}
\approx32\text{ MiB}.
$$

### Case A: one token

For (X\in\mathbb{R}^{1\times4096}), the operation (XW) performs approximately:

$$
2\times1\times4096^2
\approx33.6\text{ million FLOPs}.
$$

If one complete weight-matrix read is the dominant traffic, the idealized intensity is about:

$$
\frac{33.6\text{ million}}{33.6\text{ million bytes}
}\approx1\text{ FLOP/byte}.
$$

### Case B: 128 tokens

For (X\in\mathbb{R}^{128\times4096}), the arithmetic becomes:

$$
2\times128\times4096^2
\approx4.29\text{ billion FLOPs}.
$$

If the weights are fetched once and effectively reused across those rows, the idealized intensity relative to that weight traffic becomes:

$$
\frac{4.29\text{ billion}}{33.6\text{ million}}
\approx128\text{ FLOPs/byte}.
$$

![The same weight read can support more arithmetic as batch rows increase](assets/module-03/arithmetic-intensity.svg)

This is not a prediction that a 128-token batch runs 128 times faster. Input/output traffic increases, kernels have finite arithmetic throughput, and scheduling or memory behavior can dominate. The important conclusion is:

> **Batching can make an operation more compute-efficient because the same weights are reused across more calculations.**

An operation is approximately **memory-bound** when data movement is the main limit and **compute-bound** when arithmetic throughput is the main limit. Real kernels can also be limited by launch overhead, synchronization, occupancy, or communication.

## 6. Practical lab

The experiments below assume a CUDA-enabled PyTorch environment and one T4. The companion notebook uses CPU-safe defaults and skips CUDA-only measurements when no GPU is present.

### Experiment 1 — inspect PyTorch's VRAM accounting

```python
import gc
import torch

assert torch.cuda.is_available(), "Start a GPU-backed environment."

def memory_report(label):
    torch.cuda.synchronize()
    gib = 1024**3
    free, total = torch.cuda.mem_get_info()
    print(f"\n{label}")
    print(f"PyTorch allocated: {torch.cuda.memory_allocated() / gib:.3f} GiB")
    print(f"PyTorch reserved:  {torch.cuda.memory_reserved() / gib:.3f} GiB")
    print(f"Device free:      {free / gib:.3f} GiB")
    print(f"Device total:     {total / gib:.3f} GiB")

memory_report("Before allocation")

N = 8192
x = torch.empty((N, N), device="cuda", dtype=torch.float32)
memory_report("After allocating x")

y = torch.empty((N, N), device="cuda", dtype=torch.float16)
memory_report("After allocating y")

del x, y
gc.collect()
memory_report("After deleting tensors")

torch.cuda.empty_cache()
memory_report("After empty_cache()")
```

An (8192\times8192) FP32 tensor needs:

$$
8192^2\times4=268{,}435{,}456\text{ bytes}=256\text{ MiB}.
$$

The same-shaped FP16 tensor needs 128 MiB, so the two visible tensors require about 384 MiB together.

Interpret the counters carefully:

- **Allocated memory** is occupied by live tensors managed by PyTorch.
- **Reserved memory** is held by PyTorch's caching allocator, including unused cached blocks.
- Deleting a tensor can reduce allocated memory without immediately reducing reserved memory.
- `empty_cache()` can release unused cached blocks, but it does not free live tensors or change the model's fundamental memory requirement.

### Experiment 2 — measure effective copy bandwidth

A device-to-device copy reads the source and writes the destination. For (N) FP32 elements, nominal traffic is (N\times4\times2) bytes:

```python
import statistics

def gpu_benchmark(fn, warmup=10, repeats=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    durations = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        durations.append(start.elapsed_time(end))
    return statistics.median(durations)

# 32 million FP32 elements = 128 MiB per tensor.
N = 32 * 1024 * 1024
src = torch.randn(N, device="cuda", dtype=torch.float32)
dst = torch.empty_like(src)

ms = gpu_benchmark(lambda: dst.copy_(src))
bytes_moved = 2 * src.numel() * src.element_size()
effective_gbs = bytes_moved / (ms / 1000) / 1e9

print(f"Copy time: {ms:.3f} ms")
print(f"Nominal traffic: {bytes_moved / 1e6:.1f} MB")
print(f"Effective bandwidth: {effective_gbs:.1f} GB/s")
print("T4 nominal DRAM bandwidth: about 320 GB/s")
```

If the result is 220 GB/s, that means this copy completed its nominal read-plus-write traffic at an effective rate of 220 GB/s. It is not a direct physical DRAM-bus measurement; caching, write behavior, clocks, and system activity can influence it.

For small arrays, launch overhead and cache effects can dominate. Larger arrays make sustained memory bandwidth more visible.

### Experiment 3 — observe weight reuse as batch size grows

The matrix stays resident on the GPU while different numbers of token representations are multiplied by it:

```python
import pandas as pd

D = 4096
W = torch.randn(D, D, device="cuda", dtype=torch.float16)
results = []

for batch_size in [1, 2, 4, 8, 16, 32, 64, 128]:
    X = torch.randn(batch_size, D, device="cuda", dtype=torch.float16)
    Y = torch.empty(batch_size, D, device="cuda", dtype=torch.float16)
    ms = gpu_benchmark(lambda: torch.mm(X, W, out=Y), warmup=15, repeats=40)
    flops = 2 * batch_size * D * D
    results.append({
        "Batch": batch_size,
        "Latency ms": round(ms, 4),
        "Rows/s": round(batch_size / (ms / 1000)),
        "Achieved TFLOP/s": round(flops / (ms / 1000) / 1e12, 3),
    })

display(pd.DataFrame(results))
```

Ask:

1. Does latency increase proportionally to batch size?
2. Does the number of rows processed per second increase?
3. Does achieved TFLOP/s increase as the batch gets larger?

For many shapes, batching improves effective throughput considerably, although the exact pattern depends on the selected kernel and hardware.

## 7. Connection to vLLM: why the KV cache matters

During autoregressive generation, the Transformer needs information from previously processed tokens. Rather than recomputing all their keys and values at every step, an inference engine typically stores them in a **KV cache**. The cache itself occupies GPU memory.

Consider this illustrative configuration:

| Parameter | Value |
| --- | ---: |
| Transformer layers | 24 |
| KV attention heads | 8 |
| Dimension per KV head | 64 |
| Cached tokens | 2,048 |
| Data type | FP16 |
| Bytes per element | 2 |

For each layer and cached token, store a Key and a Value:

$$
\text{KV bytes}
=2\times L\times T\times H_{KV}\times D\times b.
$$

Substituting the values:

$$
2\times24\times2048\times8\times64\times2
=100{,}663{,}296\text{ bytes}
\approx96\text{ MiB}.
$$

For 32 requests with the same cache length:

$$
32\times96\text{ MiB}=3072\text{ MiB}\approx3\text{ GiB}.
$$

That is just KV cache, before model weights and other allocations.

![KV cache grows with layers, tokens, heads, head dimension, and dtype size](assets/module-03/kv-cache-growth.svg)

This is why KV-cache management is fundamentally a GPU memory-management problem, not only an attention-mathematics problem. PagedAttention-style systems store cache data in blocks and map logical sequences to physical blocks, allowing more flexible allocation when requests have different lengths.

## 8. Mental model and knowledge check

Registers hold per-thread working values. Shared memory lets threads within a block cooperate. Caches can reduce repeated memory traffic. VRAM holds large tensors, including model weights and KV cache. Bandwidth determines how quickly much of that data can move.

<details>
<summary>Where should a small value repeatedly used by one thread live, if resources allow?</summary>

In registers. Register pressure still matters because excessive per-thread register use can reduce the number of simultaneously resident threads or blocks.

</details>

<details>
<summary>Why do optimized matrix-multiplication kernels use shared memory?</summary>

To let threads in a block reuse a loaded tile instead of repeatedly fetching the same values from farther-away memory.

</details>

<details>
<summary>An LLM fits in VRAM but generates tokens slowly. What could explain it?</summary>

Repeated weight and KV-cache traffic, insufficient effective bandwidth, low arithmetic intensity, launch overhead, or other bottlenecks can limit performance even when capacity is sufficient.

</details>

## References

- [NVIDIA — CUDA Best Practices: Memory Optimizations](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
- [NVIDIA — Turing Tuning Guide](https://docs.nvidia.com/cuda/turing-tuning-guide/index.html)
- [PyTorch — CUDA memory management](https://pytorch.org/docs/stable/notes/cuda.html)
- [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)

