# Module 02 — GPU Architecture: SMs, CUDA Cores, Tensor Cores, and Warps

The previous chapter established that GPUs expose high throughput when a workload contains enough regular parallel work. This chapter follows one CUDA kernel through its hardware hierarchy:

$$
\text{kernel} \rightarrow \text{threads} \rightarrow \text{warps} \rightarrow \text{blocks} \rightarrow \text{SMs}.
$$

The goal is not to memorize a specification sheet. It is to understand why GPU kernels use blocks, warps, tiling, precision choices, and carefully shaped batches.

> **Reference environment:** Lightning AI · NVIDIA T4 · one GPU

## Learning objectives

By the end of this chapter, you should be able to:

- distinguish logical CUDA threads from physical CUDA cores;
- explain how 32-thread warps execute under SIMT;
- calculate warps per block and the number of active threads;
- distinguish general CUDA cores from specialized Tensor Cores;
- explain why warp divergence can reduce efficiency; and
- connect precision, batch shape, and hardware utilization to LLM inference.

## 1. What is physically inside a T4?

| Resource | T4 specification | Per-SM view |
| --- | ---: | --- |
| Streaming multiprocessors (SMs) | 40 | 40 scheduling and execution units |
| FP32 CUDA cores | 2,560 | 64 per SM |
| Tensor Cores | 320 | 8 per SM |
| Device memory | 16 GiB GDDR6 | Shared device-memory pool |
| Compute capability | 7.5 | Turing generation |

The most important component for this lesson is the **streaming multiprocessor (SM)**. An SM schedules and executes groups of GPU threads. It contains arithmetic units, warp schedulers, registers, shared memory, and other resources.

![The T4 hierarchy connects the whole GPU to SMs and execution resources](assets/module-02/t4-hierarchy.svg)

*The diagram is conceptual, not a physical floorplan. It shows where the scheduling hierarchy fits; it does not imply that every operation uses every unit at once.*

The first hierarchy to remember is:

$$
\text{GPU} \supset \text{SMs} \supset \text{execution resources}.
$$

Threads and warps are the logical work that those resources schedule.

## 2. CUDA threads are logical workers

A **CUDA thread** is one instance of a kernel's instruction stream. A **CUDA core** is a physical arithmetic execution resource inside an SM.

For one million independent additions,

$$
c_i = a_i + b_i,
$$

different logical threads can work on different indices:

```python
# Conceptual work performed by different logical threads.
c[0] = a[0] + b[0]
c[1] = a[1] + b[1]
c[2] = a[2] + b[2]
```

The GPU may create thousands or millions of logical threads, schedule them in groups, and execute them over time using a much smaller number of physical arithmetic units.

| Term | What it is |
| --- | --- |
| CUDA thread | A logical worker executing a kernel instance |
| CUDA core | Physical arithmetic hardware for supported instructions |
| SM | Hardware unit that schedules and executes thread groups |
| CUDA kernel | A function launched to run on the GPU |
| Warp | A group of 32 CUDA threads |

> **Common misconception:** Launching one million threads does not mean the T4 suddenly has one million CUDA cores. Threads are work items; cores are hardware resources that execute instructions from those work items.

## 3. Warps and SIMT

NVIDIA GPUs organize threads into groups called **warps**. One warp contains 32 threads and is a fundamental scheduling group.

Warps use **SIMT**, or *single instruction, multiple threads*. Threads normally follow a common instruction stream while applying it to different registers and data:

```text
Thread 0:  output[0] = input[0] * 2
Thread 1:  output[1] = input[1] * 2
Thread 2:  output[2] = input[2] * 2
...
Thread 31: output[31] = input[31] * 2
```

![A warp applies one instruction to 32 different data elements](assets/module-02/warp-simt.svg)

Suppose the first eight threads receive:

$$
[1,2,3,4,5,6,7,8] \rightarrow [2,4,6,8,10,12,14,16].
$$

Each thread owns its element, but the warp gives hardware a compact unit to schedule. A warp is not 32 independent CPU processes; it is 32 related thread instances moving through a common execution model.

Turing GPUs support independent thread scheduling, which gives the hardware more flexibility than a simplistic lockstep model suggests. Even so, divergent control flow can reduce efficiency because a warp may need to execute instructions for multiple paths with different subsets of lanes active.

## 4. Blocks, warps, and SMs

A kernel launch creates a **grid** of **thread blocks**. Each block is divided into warps, and blocks are assigned to available SMs.

For a block with 256 threads:

$$
\frac{256}{32}=8\text{ warps per block}.
$$

If the grid contains 100 blocks:

$$
100\times256=25{,}600\text{ threads},\qquad 100\times8=800\text{ warps}.
$$

The T4 distributes those blocks across 40 SMs over time, subject to resource limits. An SM may host multiple blocks concurrently if registers, shared memory, and other constraints allow it.

![A kernel grid is divided into blocks, warps, and threads before SM scheduling](assets/module-02/block-warp-sm-flow.svg)

Important constraints:

- A block is scheduled onto an SM; it is not permanently assigned to one CUDA core.
- A block's warps share the SM's execution resources while they are resident.
- The number of blocks that fit on an SM depends on more than thread count.
- Register demand, shared-memory use, block size, and instruction mix affect occupancy and scheduling.

For 10,000 elements and 256 threads per block:

$$
\left\lceil\frac{10{,}000}{256}\right\rceil=40\text{ blocks},
$$

so the launch contains (40\times256=10{,}240) threads. The extra 240 threads need a bounds check:

```python
if idx < num_elements:
    output[idx] = transform(input[idx])
```

Changing the block size changes the number of blocks and warps, but fewer blocks does not automatically mean faster execution.

## 5. CUDA cores versus Tensor Cores

CUDA cores are general arithmetic resources. **Tensor Cores** are specialized units designed to accelerate matrix multiply–accumulate operations for supported shapes and numerical formats.

| Resource | Best mental model | Typical work |
| --- | --- | --- |
| CUDA cores | General arithmetic lanes | Elementwise arithmetic, address calculations, and many FP32 instructions |
| Tensor Cores | Matrix-multiply engines | High-throughput matrix products in Transformer layers |

Mathematically, both can contribute to:

$$
C=AB.
$$

Tensor Cores reorganize compatible tiles into specialized instructions. The mathematical answer does not change merely because a different execution unit performs the operation, although mixed-precision rounding can change numerical details.

For example:

$$
A=\begin{bmatrix}1&2\\3&4\end{bmatrix},\quad
B=\begin{bmatrix}5&6\\7&8\end{bmatrix},\quad
AB=\begin{bmatrix}19&22\\43&50\end{bmatrix}.
$$

This (2\times2) example is for arithmetic intuition. An actual 2×2 operation is too small to use a T4's Tensor Cores efficiently; production kernels tile much larger matrices.

The T4 has eight Tensor Cores per SM, for 320 total. Peak throughput is a theoretical hardware limit, not a promise for an arbitrary PyTorch operation. Shape, dtype, layout, kernel choice, memory traffic, and utilization determine the achieved result.

### Why this matters for LLMs

Transformer layers contain many matrix multiplications: query, key, and value projections; attention output projections; feed-forward projections; and vocabulary projections.

These are strong Tensor Core candidates when shapes, precision, and kernels are compatible. On a T4, FP16 is particularly important. Unlike newer architectures, the T4 does not provide native Tensor Core support for BF16, TF32, or FP8. A configuration tuned for a newer accelerator cannot be copied to a T4 without checking supported formats.

## 6. Warp divergence

Consider a 32-thread warp running:

```python
if value > 0:
    result = value * 2
else:
    result = value + 10
```

If every thread takes the same branch, the warp follows one coherent path. If half the threads see positive values and half see negative values, both paths need work.

![Warp divergence leaves different subsets of lanes active for different paths](assets/module-02/warp-divergence.svg)

At a simplified level, the warp executes the positive-path instructions with one subset of lanes active and the negative-path instructions with the other subset active. During each path, some execution capacity is unused.

The hardware has sophisticated scheduling and reconvergence behavior, so it is inaccurate to say every divergent branch always becomes exactly two serialized passes. The practical lesson is: **data-dependent branching can reduce warp efficiency.**

Divergence can matter in variable-length sequence processing, conditional masking, Mixture-of-Experts routing, and custom activation or filtering kernels. It is not automatically the largest bottleneck; memory access, arithmetic intensity, synchronization, and launch overhead may dominate instead.

## 7. Practical experiments

The experiments use one T4 when CUDA is available. The companion notebook uses CPU-safe defaults and skips CUDA-only measurements when no GPU is present.

### Experiment 1 — inspect SM count and capabilities

```python
import subprocess
import torch

assert torch.cuda.is_available(), "Start a GPU-backed environment."
props = torch.cuda.get_device_properties(0)
print("GPU:", props.name)
print("SM count:", props.multi_processor_count)
print("Compute capability:", f"{props.major}.{props.minor}")
print("VRAM (GiB):", round(props.total_memory / 2**30, 2))
print("PyTorch:", torch.__version__)
subprocess.run(["nvidia-smi"], check=True)
```

On a T4, expect 40 SMs and compute capability 7.5. PyTorch exposes hardware properties, but it does not return a simple count of the CUDA cores actively used by one operation.

### Experiment 2 — compare FP32 and FP16 matrix multiplication

T4 Tensor Cores can accelerate compatible FP16 matrix multiplication. Warm up the operations, use CUDA events, and compare both performance and numerical error:

```python
import statistics

def benchmark(fn, warmup=15, repeats=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)

N = 2048
a32 = torch.randn(N, N, device="cuda", dtype=torch.float32)
b32 = torch.randn(N, N, device="cuda", dtype=torch.float32)
a16 = a32.half()
b16 = b32.half()

t32 = benchmark(lambda: torch.mm(a32, b32))
t16 = benchmark(lambda: torch.mm(a16, b16))
print(f"FP32: {t32:.3f} ms")
print(f"FP16: {t16:.3f} ms")
print(f"FP16 speedup: {t32 / t16:.2f}x")

c32 = torch.mm(a32, b32)
c16 = torch.mm(a16, b16).float()
relative_error = (
    torch.linalg.vector_norm(c32 - c16)
    / torch.linalg.vector_norm(c32)
).item()
print(f"Relative numerical error: {relative_error:.6f}")
```

For a large, Tensor-Core-friendly shape, FP16 will often be faster than FP32 on a T4. The exact speedup depends on the PyTorch version, CUDA/cuBLAS backend, clock state, and competing workloads. FP16 uses less storage and can use specialized instructions, but it has less precision and a narrower numerical range than FP32.

### Experiment 3 — matrix–vector versus matrix–matrix work

This connects directly to LLM decoding and batching. Use the same (4096\times4096) weight matrix with different numbers of input rows:

```python
import pandas as pd

D = 4096
W = torch.randn(D, D, device="cuda", dtype=torch.float16)
results = []

for batch in [1, 2, 4, 8, 16, 32, 64, 128, 256]:
    X = torch.randn(batch, D, device="cuda", dtype=torch.float16)
    ms = benchmark(lambda: torch.mm(X, W))
    flops = 2 * batch * D * D
    tflops_per_second = flops / (ms / 1000) / 1e12
    results.append({
        "Batch": batch,
        "Latency ms": round(ms, 4),
        "TFLOP/s achieved": round(tflops_per_second, 3),
        "Rows/s": round(batch / (ms / 1000)),
    })

display(pd.DataFrame(results))
```

The effective throughput calculation is:

$$
\text{TFLOP/s}=\frac{\text{FLOPs}}{\text{seconds}\times10^{12}}.
$$

As batch size increases, latency may increase, remain similar over some ranges, or jump at certain sizes. Rows per second can still increase substantially. That is the difference between latency and throughput.

### Experiment 4 — reason about launched warps

For 10,000 elements and 256 threads per block:

| Quantity | Calculation | Result |
| --- | --- | ---: |
| Threads per block | chosen launch parameter | 256 |
| Warps per block | (256/32) | 8 |
| Blocks | (\lceil10{,}000/256\rceil) | 40 |
| Launched threads | (40\times256) | 10,240 |
| Extra threads | (10,240-10,000) | 240 |
| Total launched warps | (40\times8) | 320 |

Fewer blocks do not necessarily mean fewer warps or faster execution. Register demand, shared-memory use, memory access patterns, scheduling, and how many blocks fit on each SM all matter.

## 8. What this means for vLLM

| GPU concept | Relevance to inference engineering |
| --- | --- |
| SMs | Hardware resources executing inference kernels |
| CUDA cores | General arithmetic across many GPU operations |
| Tensor Cores | Accelerated linear layers and attention for compatible inputs |
| Warps | Scheduling unit that shapes custom kernel execution |
| Warp divergence | Possible efficiency loss in conditional or irregular computation |
| Block size | Affects scheduling, parallelism, and resource utilization |
| FP16 execution | Especially relevant on T4 for fast matrix operations |

When you inspect vLLM or attention kernels, you will see block sizes, warp counts, vectorized memory access, tiling, and Tensor Core instruction paths. These are ways of making the algorithm fit the GPU's execution architecture.

## 9. Mental model and knowledge check

**A CUDA kernel creates logical threads → threads form warps → warps belong to blocks → blocks execute on SMs → SMs use CUDA cores, Tensor Cores, and other resources to perform the work.**

On a T4, 40 SMs contain 2,560 FP32 CUDA cores and 320 Tensor Cores. Actual inference performance depends on how effectively an operation uses those resources—not just how many exist.

<details>
<summary>Can a T4 launch 100,000 CUDA threads?</summary>

Yes. Threads are logical work items scheduled over the available hardware resources. The 2,560-core count is not a limit on the number of threads in a launch.

</details>

<details>
<summary>How many warps are in a 256-thread block?</summary>

Eight, because (256/32=8).

</details>

<details>
<summary>Why can FP16 matrix multiplication be faster on a T4?</summary>

FP16 uses less storage and can use specialized Tensor Core hardware for compatible matrix shapes. It is not automatically faster for every operation, and its numerical behavior differs from FP32.

</details>

## References

- [NVIDIA — CUDA C Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html)
- [NVIDIA — T4 GPU specifications](https://www.nvidia.com/en-us/data-center/tesla-t4/)
- [NVIDIA — Turing architecture](https://www.nvidia.com/en-us/geforce/turing/)

