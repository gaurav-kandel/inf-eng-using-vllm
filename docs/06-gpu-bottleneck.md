# Module 06 — GPU Bottlenecks: Memory Bandwidth, Compute, and the Roofline Model

When a GPU operation is slow, the right optimization depends on what is limiting it. Should you increase the batch size, use Tensor Cores, reduce data movement, change the block size, fuse kernels, or write a custom kernel?

This chapter develops a first-pass diagnostic model. You will compare memory-heavy and compute-heavy workloads, use arithmetic intensity to form a hypothesis, and test that hypothesis with measurements.

> **Reference environment:** Lightning AI · NVIDIA T4 · one GPU

## Learning objectives

By the end of this chapter, you should be able to:

- distinguish memory-bandwidth, compute, and launch-overhead bottlenecks;
- calculate arithmetic intensity in FLOPs per byte;
- apply a simplified T4 Roofline model;
- interpret vector-add, GEMM, and batch-size measurements; and
- connect bottleneck diagnosis to LLM prefill, decoding, batching, and kernel fusion.

## 1. Three reasons a GPU operation can be slow

Imagine a factory with 1,000 very fast workers. The workers still need raw materials, and each job has coordination overhead.

| Factory situation | GPU equivalent | What is limiting? |
| --- | --- | --- |
| Workers wait for material deliveries | Memory-bandwidth-bound | Data cannot arrive quickly enough |
| Materials arrive, but all workers are busy | Compute-bound | Arithmetic throughput is saturated |
| The job is tiny, but setup takes time | Launch- or scheduling-overhead-bound | Coordination dominates useful work |

Other limits exist: synchronization, occupancy, instruction dependencies, cache behavior, CPU scheduling, and GPU-to-GPU communication. These three categories are a useful starting point, not a complete diagnosis.

![A slow GPU operation can be limited by data supply, arithmetic capacity, or coordination overhead](assets/module-06/bottleneck-diagnosis.svg)

*Diagnostic checkpoint — before changing code, predict which resource the workload needs most and what measurement would support that hypothesis.*

## 2. The T4's two headline hardware limits

| Resource | T4 reference value | What it means |
| --- | ---: | --- |
| FP16 Tensor Core compute | Up to about 65 TFLOP/s | A theoretical peak for suitable mixed-precision matrix work |
| GDDR6 memory bandwidth | About 320 GB/s | A nominal external-memory rate under specified conditions |

The compute figure does not mean every Python operation reaches 65 TFLOP/s. The bandwidth figure does not mean every access achieves 320 GB/s. Actual performance depends on shape, dtype, access pattern, caches, kernel choice, clocks, and contention.

**Compute describes how quickly the GPU can calculate. Bandwidth describes how quickly it can supply and move data.**

## 3. Example: adding one million numbers

Suppose:

```python
C = A + B
```

Each array contains one million FP32 values. For each output element, the kernel approximately:

1. reads 4 bytes from (A);
2. reads 4 bytes from (B);
3. performs one floating-point addition; and
4. writes 4 bytes to (C).

So the nominal traffic is:

$$
\text{traffic per element}=12\text{ bytes},\qquad
\text{work per element}=1\text{ FLOP}.
$$

For one million elements:

| Resource | Amount |
| --- | ---: |
| Arithmetic | 1 million FLOPs |
| Nominal tensor traffic | 12 MB |

The operation performs very little arithmetic relative to the bytes it moves. Even if arithmetic units became twice as fast, the operation might barely improve if memory movement remains the limiting resource.

## 4. Arithmetic intensity

Arithmetic intensity is:

$$
I=\frac{\text{FLOPs}}{\text{Bytes transferred}}.
$$

Its unit is FLOPs per byte. It asks: *how much useful calculation happens for each byte moved?*

For vector addition:

$$
I=\frac{1}{12}=0.0833\text{ FLOP/byte}.
$$

Now consider a square (N\times N) FP16 GEMM. Under an idealized model that counts one read of (A), one read of (B), and one write of (C):

$$
\text{FLOPs}=2N^3,qquad
\text{Bytes}=3N^2\times2=6N^2.
$$

Therefore:

$$
I=\frac{2N^3}{6N^2}=\frac{N}{3}.
$$

For (N=1024), this is approximately 341 FLOPs/byte. That is an idealized tensor-traffic model, not a profiled DRAM-traffic count. Tiling and caches help real GEMM kernels approach useful data reuse.

![Vector addition has low arithmetic intensity while GEMM can reuse data across many FLOPs](assets/module-06/arithmetic-intensity-comparison.svg)

## 5. The simplified Roofline Model

The Roofline Model combines compute throughput, memory bandwidth, and arithmetic intensity:

$$
P_{\text{attainable}}
\leq\min\left(P_{\text{compute}}, I\times B\right).
$$

Where:

- (P_{\text{compute}}) is peak arithmetic throughput;
- (I) is arithmetic intensity; and
- (B) is memory bandwidth.

For an eligible T4 FP16 Tensor Core workload, use the simplified reference values:

$$
P_{\text{compute}}=65\text{ TFLOP/s},\qquad
B=320\text{ GB/s}=0.32\text{ TB/s}.
$$

If (I) is expressed in FLOPs/byte, then:

$$
P\leq\min(65,0.32I)\text{ TFLOP/s}.
$$

### Example: (I=10) FLOPs/byte

The bandwidth ceiling is:

$$
10\times320=3200\text{ GFLOP/s}=3.2\text{ TFLOP/s}.
$$

The compute ceiling is 65 TFLOP/s, so:

$$
P\leq\min(65,3.2)=3.2\text{ TFLOP/s}.
$$

The GPU may have a 65 TFLOP/s compute peak, but this workload cannot approach it if the DRAM interface supplies only 10 FLOPs per byte.

## 6. The ridge point

The **ridge point** is where the bandwidth and compute ceilings meet:

$$
I_{\text{ridge}}
=\frac{65{,}000\text{ GFLOP/s}}{320\text{ GB/s}}
\approx203\text{ FLOPs/byte}.
$$

![Simplified NVIDIA T4 FP16 Roofline model](assets/module-06/roofline-model.svg)

Within this specific model:

- below roughly 203 FLOPs/byte, the bandwidth ceiling is lower;
- above roughly 203 FLOPs/byte, the compute ceiling is lower.

This threshold is not universal for every T4 operation. FP32 scalar kernels, INT8 kernels, and other execution paths have different compute ceilings and therefore different ridge points.

## 7. Apply the model to an LLM projection

Consider:

$$
Y=XW,\qquad W\in\mathbb{R}^{4096\times4096},
$$

with FP16 values. The weight matrix occupies approximately 32 MiB.

For a batch of (M) token rows:

$$
\text{FLOPs}=2MKN,\qquad K=N=4096.
$$

If we count one read of (X), one read of (W), and one write of (Y), an idealized visible-tensor traffic model is:

$$
\text{Bytes}=2\left(MK+KN+MN\right),
$$

because FP16 uses two bytes per element. The resulting intensity is:

$$
I(M)=\frac{2MKN}{2(MK+KN+MN)}.
$$

For (M=128), this full visible-tensor model gives about 61 FLOPs/byte. If you focus only on weight traffic and assume perfect weight reuse, the corresponding weight-only ratio is about 128 FLOPs/byte. These are different assumptions; neither is a measured DRAM traffic value.

| Token rows (M) | What changes | Interpretation |
| ---: | --- | --- |
| 1 | Very little arithmetic for the weight read | Often bandwidth- or overhead-sensitive |
| 128 | More rows reuse the same weights | Higher opportunity for efficient GEMM execution |
| 512 | Much more arithmetic with unchanged weights | The simplified model can approach or cross the ridge point |

The weight matrix does not change; the number of rows does. That is the link between batching, matrix multiplication, and LLM throughput.

## 8. Practical lab

These experiments teach measurement and interpretation, not maximum benchmark scores. Use one T4 when CUDA is available. The companion notebook uses CPU-safe defaults and skips CUDA-only measurements otherwise.

### Experiment 1 — prepare a reliable GPU timer

```python
import statistics
import torch

assert torch.cuda.is_available(), "Start a GPU-backed environment."
print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)

def gpu_benchmark(fn, warmup=15, repeats=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    measurements = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        measurements.append(start.elapsed_time(end))
    return statistics.median(measurements)
```

CUDA events measure device-side elapsed time. A CPU timer that measures only Python dispatch can stop before asynchronous GPU work has completed.

### Experiment 2 — memory-heavy vector addition

```python
N = 32 * 1024 * 1024
A = torch.randn(N, device="cuda", dtype=torch.float32)
B = torch.randn(N, device="cuda", dtype=torch.float32)
C = torch.empty_like(A)

elapsed_ms = gpu_benchmark(lambda: torch.add(A, B, out=C))
nominal_bytes = N * 3 * 4  # two reads and one write of 4 bytes each
flops = N
effective_bandwidth = nominal_bytes / (elapsed_ms / 1000) / 1e9
achieved_gflops = flops / (elapsed_ms / 1000) / 1e9

print(f"Time: {elapsed_ms:.3f} ms")
print(f"Nominal traffic: {nominal_bytes / 1e6:.1f} MB")
print(f"Effective bandwidth: {effective_bandwidth:.1f} GB/s")
print(f"Arithmetic throughput: {achieved_gflops:.2f} GFLOP/s")
print(f"Arithmetic intensity: {flops / nominal_bytes:.4f} FLOP/byte")
print("Correct:", torch.allclose(C, A + B))
```

If the effective bandwidth is 240 GB/s, that is a meaningful fraction of the T4's nominal 320 GB/s and supports the hypothesis that the operation is using the memory subsystem. It does not prove exactly how many bytes physically traveled to GDDR6; the calculation uses nominal tensor traffic.

**Potential improvement: kernel fusion.** For (D=(A+B)\times2), a naive two-kernel implementation may write an intermediate result and read it again. A fused kernel can perform both operations before writing the final output, reducing intermediate traffic and launch overhead.

### Experiment 3 — compute-heavy FP16 GEMM

```python
N = 4096
A = torch.randn(N, N, device="cuda", dtype=torch.float16)
B = torch.randn(N, N, device="cuda", dtype=torch.float16)
C = torch.empty_like(A)

elapsed_ms = gpu_benchmark(lambda: torch.mm(A, B, out=C))
flops = 2 * N**3
bytes_minimum = 3 * N**2 * 2  # ideal A, B, and C tensor traffic
achieved_tflops = flops / (elapsed_ms / 1000) / 1e12
ideal_intensity = flops / bytes_minimum

print(f"Time: {elapsed_ms:.3f} ms")
print(f"Achieved throughput: {achieved_tflops:.2f} TFLOP/s")
print(f"Ideal arithmetic intensity: {ideal_intensity:.1f} FLOP/byte")
print("T4 reference FP16 Tensor Core peak: about 65 TFLOP/s")
```

For this square GEMM:

$$
I=\frac{4096}{3}\approx1365\text{ FLOPs/byte},
$$

which is above the simplified ridge point. That makes it a candidate to be compute-bound, but high idealized intensity is not proof. A definitive diagnosis needs measured traffic and utilization counters.

### Experiment 4 — watch the apparent bottleneck change with (M)

```python
import pandas as pd
import matplotlib.pyplot as plt

K = 4096
N = 4096
W = torch.randn(K, N, device="cuda", dtype=torch.float16)
results = []

for M in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]:
    X = torch.randn(M, K, device="cuda", dtype=torch.float16)
    Y = torch.empty(M, N, device="cuda", dtype=torch.float16)
    ms = gpu_benchmark(lambda: torch.mm(X, W, out=Y), warmup=15, repeats=40)
    flops = 2 * M * K * N
    ideal_bytes = 2 * (M * K + K * N + M * N)
    results.append({
        "M": M,
        "Latency ms": ms,
        "TFLOP/s": flops / (ms / 1000) / 1e12,
        "Ideal FLOPs/byte": flops / ideal_bytes,
        "Rows/sec": M / (ms / 1000),
    })
    del X, Y

df = pd.DataFrame(results)
display(df.round(3))

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(df["M"], df["TFLOP/s"], marker="o")
ax.set_xscale("log", base=2)
ax.set_xlabel("Rows processed together (M)")
ax.set_ylabel("Achieved TFLOP/s")
ax.set_title("GEMM efficiency versus batch size")
ax.grid(alpha=0.3)
plt.show()
```

For small (M), the GPU may perform far below its arithmetic peak. As (M) increases, optimized matrix kernels can use parallelism, Tensor Cores, and data reuse more effectively. Performance may level off or change irregularly because kernel selection and resource limits also change.

### Experiment 5 — launch overhead for tiny workloads

```python
import pandas as pd

results = []
for N in [32, 128, 1024, 8192, 65536, 1_048_576]:
    A = torch.ones(N, device="cuda")
    B = torch.ones(N, device="cuda")
    C = torch.empty_like(A)
    ms = gpu_benchmark(lambda: torch.add(A, B, out=C), warmup=30, repeats=100)
    results.append({
        "Elements": N,
        "Kernel ms": ms,
        "Nanoseconds/element": ms * 1e6 / N,
    })

display(pd.DataFrame(results).round(4))
```

For very small (N), kernel time may barely change as the number of elements increases. That is a clue that fixed launch or dispatch overhead is significant. CUDA events measure the GPU timeline; complete serving latency also includes host-side scheduling and synchronization.

## 9. Bottleneck diagnosis workflow

![A first-pass workflow for diagnosing a slow GPU operation](assets/module-06/diagnosis-workflow.svg)

Use this loop:

1. **Measure** latency, FLOPs, nominal bytes, and batch shape.
2. **Form a hypothesis**: bandwidth, compute, launch overhead, occupancy, synchronization, or communication.
3. **Choose a targeted change**:
   - memory-limited → reduce traffic, reuse data, fuse operations, or improve layout;
   - compute-limited → optimize GEMM, precision, Tensor Core use, or tiling;
   - overhead-limited → reduce launches, fuse work, or consider CUDA Graphs.
4. **Benchmark again** and check whether the suspected metric improved.

Do not diagnose from GPU utilization alone. A high utilization percentage does not tell you whether the GPU is using compute units, waiting on memory, or busy with inefficient work.

### Connection to LLM serving

| Inference situation | Common constraint | Potential optimization |
| --- | --- | --- |
| Single-user decode | Weight/KV-cache traffic or small-kernel inefficiency | Quantization, cache-aware kernels, and reuse |
| Long prompt prefill | Arithmetic throughput and attention movement | Efficient GEMM, tiling, and FlashAttention-style kernels |
| Many concurrent requests | Utilization, scheduling, and KV-cache capacity | Continuous batching and memory management |
| Many tiny GPU operations | Kernel-launch overhead | Kernel fusion and CUDA Graphs |
| Long-context decoding | KV-cache reads and attention processing | GQA/MQA, cache layout, and efficient attention kernels |

These are common patterns, not universal rules. Measurements are what turn a hypothesis into a diagnosis.

## 10. Mental model and knowledge check

1. Arithmetic intensity tells you how much calculation occurs per byte moved.
2. The Roofline Model combines compute capacity and memory bandwidth.
3. A slow operation may be memory-bound, compute-bound, overhead-bound, or limited by another architectural resource.

<details>
<summary>A kernel performs one addition for every 12 bytes moved. What should you investigate first?</summary>

Memory bandwidth and the possibility of reducing data movement.

</details>

<details>
<summary>A workload requires 100 FLOPs/byte. What is its simplified T4 bandwidth ceiling?</summary>

(100\times320=32{,}000\) GFLOP/s, or 32 TFLOP/s, before comparing it with the 65 TFLOP/s compute ceiling.

</details>

<details>
<summary>Why can processing 128 token rows together be more efficient than one row?</summary>

Weight reuse increases the amount of arithmetic performed for each byte of weight traffic and gives the GPU more parallel work.

</details>

<details>
<summary>Why can a tiny GPU kernel still take measurable time?</summary>

Launch and dispatch overhead can dominate when useful arithmetic is tiny.

</details>

## References

- [NVIDIA — T4 technical specifications](https://www.nvidia.com/en-us/data-center/tesla-t4/)
- [NVIDIA Nsight Compute — Roofline Analysis](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
- [PyTorch — CUDA semantics and benchmarking](https://docs.pytorch.org/docs/stable/notes/cuda.html)
- [Dive into Deep Learning — The performance model](https://d2l.ai/chapter_computational-performance/performance-model.html)

