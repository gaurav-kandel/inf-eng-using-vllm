# Module 01 — CPU vs GPU: Parallel Computing from Scratch

This chapter builds the first mental model for GPU work: a CPU is optimized to make a small number of independent instruction streams progress quickly, while a GPU is optimized to keep many similar arithmetic operations in flight. The distinction is about workload shape—not a claim that one processor is always faster.

You will connect that idea to PyTorch tensors, CUDA execution, timing, and the memory budget of an NVIDIA T4. The companion notebook contains CPU-safe versions of the experiments and uses a GPU automatically when CUDA is available.

> **Reference environment:** Lightning AI · NVIDIA T4 · 16 GiB VRAM · one GPU

## Learning objectives

By the end of this chapter, you should be able to:

- explain the difference between latency, throughput, and parallelism;
- trace a PyTorch matrix multiplication from Python to a CUDA device;
- benchmark CPU and GPU work without accidentally timing only kernel launch;
- estimate FLOPs, tensor storage, and the cost of CPU–GPU transfers; and
- relate these ideas to LLM prefill, decoding, KV caching, and batching.

## 1. One workload, many independent dot products

Imagine comparing one query embedding with 10,000 product embeddings. Each vector has 512 values. For product \(i\), the similarity score is:

$$
s_i = q^\top p_i = \sum_{j=1}^{512} q_j p_{i,j}.
$$

The scores are independent, so the work can be arranged as one matrix–vector multiplication:

$$
\mathbf{s} = Pq, \qquad P \in \mathbb{R}^{10{,}000\times512}.
$$

That is approximately \(10{,}000 \times 512 \times 2 = 10.24\) million FLOPs when multiplication and addition are counted separately. It is parallel-friendly, but the amount of work is still small enough that setup and data-transfer costs can matter.

For a concrete search query, imagine that \(q\) represents “Red Nike running shoes.” The mathematical operation is the same whether the gallery has four rows or 10,000 rows; only the amount of independent work changes.

![One query is compared with many independent product embeddings](assets/module-01/embedding-parallelism.svg)

*Visual checkpoint — pause and predict: if the gallery grows from 10,000 to 1,000,000 embeddings, which part of the workload grows, and which launch or setup costs stay roughly fixed?*

### CPU and GPU: different strengths

| Processor | What it emphasizes | Typical strength |
| --- | --- | --- |
| CPU | A smaller number of sophisticated, flexible cores | Low-latency control flow, branching, and varied programs |
| GPU | Many parallel execution lanes | High throughput for large amounts of regular arithmetic |

Modern CPUs also parallelize with multiple cores, SIMD/vector instructions, optimized matrix libraries, and threads. The useful distinction is what each architecture emphasizes, not a claim that CPUs cannot do parallel work.

## 2. Latency, throughput, and parallelism

These terms answer different questions:

| Concept | Question it answers | LLM-serving example |
| --- | --- | --- |
| Latency | How long does one request or operation take? | Time to first token or time per output token |
| Throughput | How much work finishes per second? | Tokens generated per second across requests |
| Parallelism | How much independent work can run together? | Matrix tiles, tokens, or requests processed concurrently |

For a tiny task, a CPU may win because GPU launch, scheduling, and synchronization costs are visible. For a large batch of similar tasks, a GPU can win by sharing the work across many execution lanes. Batching improves the chance that the GPU stays busy, but it can increase queueing latency; serving systems balance both goals.

### A simple thought experiment

Suppose a CPU completes one small task every 2 ms. One task takes about 2 ms. If 1,000 independent tasks are handled one after another, the total is about 2,000 ms. A GPU that processes the batch in 20 ms has much higher throughput, even if its single-task latency is worse.

The numbers are illustrative, not a benchmark. Real results depend on kernel choice, vectorization, tensor shapes, memory transfers, synchronization, and batch size.

> **Key lesson:** A GPU becomes especially powerful when there is enough regular work to keep its execution resources busy.

## 3. What PyTorch does with a CUDA tensor

Consider this operation:

```python
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
A = torch.randn(1024, 1024, device=device)
B = torch.randn(1024, 1024, device=device)
C = A @ B
```

The Python expression is a request to PyTorch; Python is not performing each multiplication itself. The path is approximately:

1. The CPU process creates or receives tensors.
2. PyTorch dispatches the matrix multiplication to a native backend.
3. If the tensors are on CUDA, the backend launches GPU work, often through cuBLAS.
4. The GPU executes the operation across streaming multiprocessors (SMs), possibly using Tensor Cores for suitable shapes and dtypes.
5. `C` remains on the device until you explicitly copy it back with `C.cpu()`.

![A CUDA matrix multiplication moves from Python dispatch to GPU execution](assets/module-01/cuda-operation-flow.svg)

*The CPU remains involved as the host: it dispatches work and coordinates the program. The arithmetic runs on the device when the tensors are CUDA tensors.*

### Why naive GPU timing is misleading

GPU work is commonly asynchronous from the CPU's point of view. The CPU may continue after enqueueing a kernel while the GPU is still working. Therefore, this is not a reliable GPU benchmark:

```python
import time

start = time.perf_counter()
C = A @ B
elapsed = time.perf_counter() - start
```

For a simple wall-clock measurement, synchronize before reading the clock:

```python
if device.type == "cuda":
    torch.cuda.synchronize()

start = time.perf_counter()
C = A @ B

if device.type == "cuda":
    torch.cuda.synchronize()

elapsed = time.perf_counter() - start
```

For more focused device-side measurements, CUDA events are often preferable because they measure elapsed time on the GPU stream. The laboratory below uses both approaches deliberately.

## 4. Meet the NVIDIA T4

The T4 is a Turing-generation accelerator designed for inference and other throughput-oriented workloads. It has dedicated Tensor Cores and 16 GiB of GDDR6 device memory.

| Specification | NVIDIA T4 |
| --- | --- |
| CUDA cores | 2,560 |
| Tensor Cores | 320 |
| Device memory | 16 GiB GDDR6 |
| Memory bandwidth | About 300 GB/s |
| Compute capability | 7.5 |
| Native Tensor Core formats | FP16 and INT8 among supported modes; not BF16 or FP8 |

Do not interpret 2,560 CUDA cores as 2,560 independent CPU-like processors. GPU instructions execute in groups under a specialized execution model.

Three T4s provide 48 GiB of **aggregate** memory. They do not create one automatically shared 48 GiB memory pool. Multi-GPU execution requires partitioning, scheduling, and communication.

### GPU memory arithmetic

For one million elements:

| Data type | Bytes per element | Approximate storage |
| --- | ---: | ---: |
| FP32 | 4 | 4 MB |
| FP16 | 2 | 2 MB |
| INT8 | 1 | 1 MB |

Inference must fit model weights, activations, KV cache, and temporary workspace in the available device memory. These are storage estimates, not a complete prediction of runtime allocation or memory traffic.

## 5. Worked example: a \(1024\times1024\) matrix multiplication

Suppose:

$$
A_{1024\times1024}B_{1024\times1024}=C_{1024\times1024}.
$$

### Arithmetic

Each output element uses 1,024 multiply–accumulate pairs. There are \(1024^2\) output elements. Counting one multiplication and one addition as two FLOPs:

$$
\text{FLOPs} \approx 2\times1024^3 = 2{,}147{,}483{,}648.
$$

That is about **2.15 GFLOPs** for one matrix multiplication.

### Visible tensor storage

In FP16, one element consumes two bytes. One matrix requires:

$$
1024^2\times2 = 2{,}097{,}152\text{ bytes} \approx 2\text{ MiB}.
$$

The visible tensors \(A\), \(B\), and \(C\) therefore require about 6 MiB together. That is a lower bound on tensor storage, not a promise about total memory traffic: kernels also use caches, registers, and possibly workspace.

### Why matrix multiplication maps well to GPUs

Different output elements can be computed in parallel. Optimized kernels divide matrices into tiles and reuse input values to reduce repeated memory accesses. This regular structure gives the GPU enough independent work to expose its throughput.

## 6. Hands-on laboratory

The examples below assume a CUDA-enabled PyTorch installation and one T4. The companion notebook uses CPU-safe defaults and selects CUDA opportunistically, so it can also run on a CPU-only machine.

We will measure:

1. device information and configuration;
2. loop versus vectorized embedding comparisons;
3. CPU versus GPU matrix multiplication;
4. the point at which larger workloads make GPU parallelism more useful; and
5. GPU-only computation versus an end-to-end path that includes transfers.

### Experiment 0 — inspect the device

```python
import platform
import subprocess
import torch

print("Python:", platform.python_version())
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

assert torch.cuda.is_available(), "Select a GPU-backed environment."

print("CUDA runtime:", torch.version.cuda)
print("GPU count:", torch.cuda.device_count())

for idx in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(idx)
    print(f"\nGPU {idx}: {props.name}")
    print("Memory (GiB):", round(props.total_memory / 1024**3, 2))
    print("Compute capability:", f"{props.major}.{props.minor}")
    print("Multiprocessors:", props.multi_processor_count)

print("\nNVIDIA-SMI:")
subprocess.run(["nvidia-smi"], check=True)
```

Expected: a T4 should report approximately 16 GiB of memory and compute capability 7.5. The number of visible GPUs depends on the environment configuration.

### Experiment 1 — loop versus vectorized embedding comparisons

Both implementations compute the same 10,000 dot products. The vectorized form exposes one larger operation to PyTorch, while the loop adds Python-level overhead:

```python
import time

num_products, embedding_dim = 10_000, 512
query = torch.randn(embedding_dim, device="cuda")
gallery = torch.randn(num_products, embedding_dim, device="cuda")

def sync():
    torch.cuda.synchronize()

sync()
start = time.perf_counter()
loop_scores = torch.stack([torch.dot(query, row) for row in gallery])
sync()
loop_ms = (time.perf_counter() - start) * 1000

sync()
start = time.perf_counter()
vectorized_scores = gallery @ query
sync()
vectorized_ms = (time.perf_counter() - start) * 1000

print(f"loop:       {loop_ms:.3f} ms")
print(f"vectorized: {vectorized_ms:.3f} ms")
print("same values:", torch.allclose(loop_scores, vectorized_scores, atol=1e-5))
```

The vectorized operation is not magically doing different mathematics. It gives the backend a larger, more regular operation to optimize and avoids repeatedly crossing the Python-to-kernel boundary.

### Experiment 2 — CPU versus GPU matrix multiplication

Warm up each operation before measuring it. Use a wall clock for CPU work and CUDA events for device work:

```python
import statistics
import time

torch.set_num_threads(min(4, torch.get_num_threads()))

def cpu_benchmark(fn, warmup=5, repeats=20):
    for _ in range(warmup):
        fn()

    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        timings.append((time.perf_counter() - start) * 1000)
    return statistics.median(timings)

def gpu_benchmark(fn, warmup=10, repeats=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    timings = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        timings.append(start.elapsed_time(end))
    return statistics.median(timings)

N = 1024
A_cpu = torch.randn(N, N, dtype=torch.float32)
B_cpu = torch.randn(N, N, dtype=torch.float32)
A_gpu = A_cpu.to("cuda")
B_gpu = B_cpu.to("cuda")

cpu_ms = cpu_benchmark(lambda: A_cpu @ B_cpu)
gpu_ms = gpu_benchmark(lambda: A_gpu @ B_gpu)

print(f"CPU: {cpu_ms:.3f} ms")
print(f"GPU: {gpu_ms:.3f} ms")
print(f"Speedup: {cpu_ms / gpu_ms:.2f}x")

# Validate that the two implementations agree within FP32 tolerance.
C_cpu = A_cpu @ B_cpu
C_gpu = (A_gpu @ B_gpu).cpu()
print("Results close:", torch.allclose(C_cpu, C_gpu, rtol=1e-3, atol=1e-3))
```

Use FP32 for this first comparison. Exact speedups depend on the CPU model, thread configuration, GPU clocks, PyTorch build, and surrounding software. Record the measured CPU and GPU times rather than copying a benchmark number from elsewhere.

### Experiment 3 — when does the GPU become faster?

GPU parallelism is not free. Kernel launch, scheduling, and transfer overheads are easier to see when the matrix is small. Vary the matrix dimension and record the crossover behavior:

```python
import pandas as pd
import matplotlib.pyplot as plt

sizes = [32, 64, 128, 256, 512, 1024, 2048]
rows = []

for n in sizes:
    A = torch.randn(n, n, dtype=torch.float32)
    B = torch.randn(n, n, dtype=torch.float32)
    A_cuda = A.to("cuda")
    B_cuda = B.to("cuda")

    cpu_ms = cpu_benchmark(lambda: A @ B, warmup=3, repeats=10)
    gpu_ms = gpu_benchmark(lambda: A_cuda @ B_cuda, warmup=5, repeats=20)
    flops = 2 * n**3

    rows.append({
        "matrix size": n,
        "CPU ms": round(cpu_ms, 4),
        "GPU ms": round(gpu_ms, 4),
        "GPU speedup": round(cpu_ms / gpu_ms, 2),
        "GFLOPs": round(flops / 1e9, 3),
    })

df = pd.DataFrame(rows)
display(df)

plt.figure(figsize=(8, 4))
plt.plot(df["matrix size"], df["CPU ms"], "o-", label="CPU")
plt.plot(df["matrix size"], df["GPU ms"], "o-", label="GPU")
plt.xscale("log", base=2)
plt.yscale("log")
plt.xlabel("Matrix dimension N")
plt.ylabel("Execution time (ms)")
plt.title("CPU versus GPU matrix multiplication")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
```

**Change → observation → lesson:**

1. Change the matrix size from 32 to 2,048.
2. Observe whether fixed overhead is less dominant for larger matrices.
3. Learn why larger, regular workloads usually expose more GPU throughput.

Do not treat the graph's crossover point as universal. Highly optimized CPU libraries, precision, power state, kernel selection, and the software environment can all change it.

### Experiment 4 — measure transfer overhead

Suppose an application receives tensors in CPU RAM, sends them to the GPU, computes a result, and copies that result back. The end-to-end path includes more than arithmetic:

```python
N = 1024
A_cpu = torch.randn(N, N)
B_cpu = torch.randn(N, N)
A_gpu = A_cpu.to("cuda")
B_gpu = B_cpu.to("cuda")

# The tensors are already resident on the GPU.
gpu_compute_ms = gpu_benchmark(lambda: A_gpu @ B_gpu)

def full_pipeline():
    x = A_cpu.to("cuda")
    y = B_cpu.to("cuda")
    z = x @ y
    return z.cpu()  # Blocks until the result is available on the host.

# CPU wall time includes transfers, allocation, dispatch, and computation.
full_ms = cpu_benchmark(full_pipeline, warmup=5, repeats=20)

print(f"GPU-only execution: {gpu_compute_ms:.3f} ms")
print(f"End-to-end execution: {full_ms:.3f} ms")
print(f"Difference: {full_ms - gpu_compute_ms:.3f} ms")
```

The difference is not a pure PCIe bandwidth measurement. It also includes host-side allocation, dispatch overhead, and the fact that the two timings use different measurement methods. The experiment's purpose is to make data movement visible.

> **Serving lesson:** Keep frequently reused data on the GPU when possible. During autoregressive decoding, model weights, KV cache, and most intermediate tensors remain on the device; the CPU coordinates requests and receives token outputs. Copying a multi-billion-parameter model from CPU RAM into VRAM for every generated token would be impractical.

## 7. Connecting CPU versus GPU to LLM inference

Consider a chatbot request: “Explain how attention works.” A typical GPU-backed path includes:

- **CPU:** receives the API request, tokenizes input, schedules work, dispatches GPU operations, and coordinates output streaming;
- **GPU:** performs embedding lookups and neural-network layers, runs matrix multiplications and attention, reads and writes the KV cache, and computes output logits.

Individual systems may place tokenization, sampling, and other operations differently. The useful point is that inference is a pipeline crossing a host–device boundary, not one giant operation.

### Prefill versus decode

![Prefill exposes parallel prompt work while decode advances one next-token step at a time](assets/module-01/prefill-decode-comparison.svg)

*Visual checkpoint — ask which phase has more independent token positions. Then ask which phase is more likely to expose a memory-bandwidth bottleneck for a small batch.*

LLM inference usually has two computational phases:

| Phase | What happens | Typical hardware implication |
| --- | --- | --- |
| Prefill | The prompt is processed. Many token positions can be handled in parallel, subject to causal attention. | More matrix work; often compute-intensive |
| Decode | New tokens are generated autoregressively, one next-token step at a time per sequence. | Smaller operations; often sensitive to memory traffic and KV-cache movement |

Prefill can expose substantial parallel matrix computation. Decode, especially for small batches, may be limited by moving model weights and other data through GPU memory rather than by raw arithmetic capacity.

That is why inference engineers care about memory bandwidth, KV caching, and continuous batching—not only peak TFLOPs.

## 8. Why batching changes arithmetic intensity

Imagine a Transformer linear layer:

$$
Y = XW,
$$

where \(W\in\mathbb{R}^{4096\times4096}\) and the weights are FP16.

The weight matrix occupies:

$$
4096^2\times2 = 33{,}554{,}432\text{ bytes} \approx 32\text{ MiB}.
$$

Compare two cases:

| Case | Approximate arithmetic |
| --- | ---: |
| One token | 33.6 million FLOPs |
| 128 tokens | 4.295 billion FLOPs |

The second case performs 128 times as much arithmetic with the same weight matrix. If the weights can be reused efficiently during the operation, the GPU performs more calculations for each byte of weight data fetched from VRAM. This is an increase in **arithmetic intensity**.

A single-token matrix–vector operation may be constrained by memory bandwidth, while a larger batched matrix multiplication can make better use of the GPU's compute capacity. Batching 128 tokens does not guarantee 128 times the throughput or lower latency; memory traffic, kernel implementation, queueing, and utilization still matter. It does explain why high-throughput serving systems combine compatible work.

## 9. Mental model and checklist

When deciding whether a GPU will help, ask:

1. Is there enough independent, regular work to keep the device busy?
2. Are the tensors already on the device, or will transfer time dominate?
3. Are the shape and dtype friendly to the available kernels and Tensor Cores?
4. Did the measurement include warm-up and synchronization?
5. Is the limit compute, memory bandwidth, launch overhead, or queueing latency?

The useful rule is: **GPUs are throughput machines, and throughput appears only when workload, data placement, and measurement all line up.**

## 10. Knowledge check

<details>
<summary>Why can a CPU beat a GPU for one tiny operation?</summary>

The GPU may pay launch, transfer, and synchronization overheads that are larger than the arithmetic itself. A CPU can complete the small operation directly with low coordination cost.

</details>

<details>
<summary>Why does a naive wall-clock timer under-report CUDA work?</summary>

CUDA operations are often queued asynchronously. The CPU timer can stop after the operation is enqueued but before the GPU finishes. Synchronization or CUDA events make the measured interval include device completion.

</details>

<details>
<summary>Why might batching 128 tokens improve throughput?</summary>

More arithmetic can reuse the same weight data and keep more execution resources occupied. The result depends on memory traffic and kernel efficiency, so the improvement is not necessarily linear.

</details>

## References

- [NVIDIA — CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html)
- [PyTorch — CUDA semantics and asynchronous execution](https://docs.pytorch.org/docs/stable/notes/cuda.html)
- [NVIDIA — T4 GPU specifications](https://www.nvidia.com/en-us/data-center/tesla-t4/)
