# Module 08 — GPU Benchmarking Lab: Measure Your T4

This lab turns the previous GPU concepts into measurements. You will compare CPU and GPU matrix multiplication, estimate effective memory bandwidth, measure FP16 GEMM throughput, sweep token-batch size, and place the results on an idealized Roofline chart.

The central idea is simple: a GPU is not “fast” in one universal way. The same T4 can be limited by launch overhead, memory movement, arithmetic throughput, or the shape of the work. Measure the workload you actually care about before choosing an optimization.

> **Reference environment:** one NVIDIA T4 in a GPU-backed notebook environment. The calculators and CPU experiment also run without CUDA; GPU-only experiments skip themselves when no CUDA device is visible.

## Learning objectives

By the end of this lab, you should be able to:

- time CPU and CUDA work without confusing queueing time with execution time;
- calculate traffic-based effective bandwidth and achieved TFLOP/s;
- explain why larger GEMM shapes often use Tensor Cores more efficiently;
- connect token batch size to arithmetic intensity and rows per second; and
- use a Roofline plot as a bottleneck hypothesis rather than as proof from hardware counters.

## 1. The experiment map

![The five measurements and the questions they answer](assets/module-08/benchmark-flow.svg)

| Experiment | Measurement | Inference-engineering question |
| --- | --- | --- |
| CPU vs GPU GEMM | execution time and speedup | At what shape does GPU launch and transfer overhead become worthwhile? |
| Copy and vector add | effective GB/s | How much data movement can this kernel expose? |
| FP16 square GEMM | achieved TFLOP/s | How efficiently does the workload use Tensor Core-friendly arithmetic? |
| Fixed-weight GEMM sweep | rows/s and TFLOP/s | How does token batching change decode-like work? |
| Roofline overlay | throughput versus ideal ceiling | Is the observed result consistent with a compute or bandwidth limitation? |

The notebook records measured values only. It does not fabricate expected benchmark numbers.

## 2. Two T4 reference ceilings

Use these published or representative values as context, not as targets that every kernel must reach:

| Reference | Value | Meaning |
| --- | ---: | --- |
| FP16 mixed-precision peak | approximately 65 TFLOP/s | theoretical Tensor Core ceiling for suitable dense operations |
| External memory bandwidth | approximately 320 GB/s | nominal T4 memory-bandwidth specification |

Some T4 documentation reports approximately 300 GB/s. This lab uses 320 GB/s consistently for its illustrative Roofline. Real results depend on clocks, kernel choice, cache behavior, tensor shapes, software versions, and other workloads sharing the device.

### Keep the units separate

If a kernel transfers 240 MB in 1 ms, its traffic-based effective bandwidth is:

$$
\frac{240\ \mathrm{MB}}{0.001\ \mathrm{s}}=240\ \mathrm{GB/s}.
$$

If a kernel performs 20 billion floating-point operations in 2 ms, its achieved arithmetic throughput is:

$$
\frac{20\times10^9}{0.002\ \mathrm{s}}=10\ \mathrm{TFLOP/s}.
$$

GB/s describes an assumed amount of data movement per unit time. TFLOP/s describes arithmetic work per unit time. They answer different questions.

## 3. Benchmark methodology

GPU launches are asynchronous from the CPU’s perspective. A CPU timer around a CUDA call can measure only the time needed to enqueue work. The notebook therefore:

1. warms up each operation so one-time setup is not included in the sample;
2. records CUDA events around GPU work;
3. synchronizes before reading elapsed GPU time;
4. uses preallocated output buffers where possible; and
5. reports the median of repeated samples.

![CUDA event timing measures completed device work after warmup](assets/module-08/timing-method.svg)

The CPU comparison uses `time.perf_counter()` around an already allocated operation. CPU thread count is recorded as a benchmark setting, not treated as a property of the GPU.

## 4. Prepare the environment

Open a GPU-backed notebook environment and select one T4 if you want to run the CUDA experiments. No model download or custom CUDA compilation is required. Keep the device reasonably idle; other processes can distort timing.

The notebook uses PyTorch, pandas, matplotlib, and NumPy. Run it top-to-bottom so the result tables exist before the Roofline and export cells.

The setup pattern is:

```python
import gc
import platform
import statistics
import subprocess
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

torch.manual_seed(7)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Python:", platform.python_version())
print("PyTorch:", torch.__version__)
print("Device:", device)

if device.type == "cuda":
    props = torch.cuda.get_device_properties(0)
    print("GPU:", props.name)
    print("VRAM (GiB):", round(props.total_memory / 2**30, 2))
    print("SMs:", props.multi_processor_count)
    print("Compute capability:", f"{props.major}.{props.minor}")
    subprocess.run(["nvidia-smi"], check=False)
```

## 5. Experiment 1 — CPU versus GPU matrix multiplication

This experiment compares FP32 square GEMM. Inputs are allocated before timing, so the measured region is matrix multiplication rather than host-to-device transfer.

```python
def gpu_ms(fn, warmup=10, repeats=30):
    """Median CUDA execution time in milliseconds."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop))
    return statistics.median(samples)


def cpu_ms(fn, warmup=3, repeats=10):
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append(1000 * (time.perf_counter() - start))
    return statistics.median(samples)
```

For each dimension, allocate CPU and GPU inputs separately, time `torch.mm`, and calculate `CPU time / GPU time`. A small matrix may not reward GPU execution because launch overhead and fixed dispatch costs are large relative to the arithmetic work. The crossover is machine- and software-specific.

## 6. Experiment 2 — effective memory bandwidth

Use a large GPU-to-GPU copy and a vector addition. The traffic assumptions are:

- copy: one read plus one write, or `2 × N × sizeof(dtype)` bytes;
- vector add: two reads plus one write, or `3 × N × sizeof(dtype)` bytes.

```python
n = 32 * 1024 * 1024
src = torch.randn(n, device="cuda", dtype=torch.float32)
dst = torch.empty_like(src)
a = torch.randn(n, device="cuda", dtype=torch.float32)
b = torch.randn(n, device="cuda", dtype=torch.float32)
c = torch.empty_like(a)

copy_ms = gpu_ms(lambda: dst.copy_(src))
add_ms = gpu_ms(lambda: torch.add(a, b, out=c))

copy_bytes = 2 * n * 4
add_bytes = 3 * n * 4
copy_gbs = copy_bytes / (copy_ms / 1000) / 1e9
add_gbs = add_bytes / (add_ms / 1000) / 1e9
```

This is a **traffic-based throughput estimate**, not a hardware-counter measurement of physical DRAM transactions. Cache effects, compiler choices, clocks, overhead, and the exact traffic assumption can make the result differ from the nominal 320 GB/s specification. An apparent value above the specification is a reason to inspect the measurement—not evidence that the physical memory bus exceeded its limit.

## 7. Experiment 3 — FP16 GEMM throughput

For an `N × N` matrix multiplication, the usual operation count is approximately:

$$
\mathrm{FLOPs}=2N^3.
$$

The notebook sweeps `[256, 512, 1024, 2048, 4096]` with FP16 inputs and preallocated outputs. It computes:

$$
\mathrm{TFLOP/s}=\frac{2N^3}{t\times10^{12}},
$$

where `t` is measured in seconds.

Small shapes may underuse the GPU because there are fewer tiles and less parallel work to keep the SMs busy. Larger shapes may approach a higher fraction of the theoretical ceiling, but the measured number remains workload-specific.

![Larger GEMM shapes expose more parallel work while fixed-weight batching changes traffic reuse](assets/module-08/gemm-shapes.svg)

## 8. Experiment 4 — fixed weights and token batch size

The notebook approximates a Transformer linear layer:

$$
Y_{M\times N}=X_{M\times K}W_{K\times N}.
$$

`M=1` resembles a small decode projection: one token row uses a large fixed weight matrix. Larger `M` resembles more tokens processed together and can reuse the weights across more rows. This is **not** a whole-model prefill/decode benchmark; it isolates one matrix multiplication.

For each `M` in `[1, 2, 4, ..., 1024]`, the notebook reports:

- latency in milliseconds;
- rows per second, `M / seconds`;
- achieved TFLOP/s; and
- idealized FLOPs per byte using minimum tensor traffic.

Batching can improve arithmetic utilization and rows per second, but it can also increase latency and memory pressure. A serving system must choose a batch policy against both throughput and latency targets.

## 9. Experiment 5 — the idealized Roofline overlay

The Roofline model combines a compute ceiling and a bandwidth ceiling:

$$
P(I)=\min(P_{\max}, I\times B),
$$

where `I` is arithmetic intensity in FLOPs/byte, `B` is bandwidth in bytes/s, and `P_max` is peak arithmetic throughput.

With the illustrative T4 values:

$$
I_{\mathrm{ridge}}=\frac{65\times10^{12}}{320\times10^9}
\approx203.1\ \mathrm{FLOPs/byte}.
$$

![The Roofline chart has a bandwidth slope, a ridge point, and a compute ceiling](assets/module-08/roofline-model.svg)

The notebook overlays measured GEMM points on a theoretical curve. Its intensity uses minimum tensor traffic, not physical DRAM traffic. Therefore, a point’s position suggests a hypothesis; it does not prove the kernel is bandwidth-bound or compute-bound. Confirm strong claims with profiler counters and end-to-end measurements.

## 10. Export and interpret the report

The notebook writes each result table to `module08_results/`:

```python
output_dir = Path("module08_results")
output_dir.mkdir(exist_ok=True)
for name, frame in results.items():
    frame.to_csv(output_dir / f"{name}.csv", index=False)
```

Use the resulting measurements to answer:

| Experiment | Inspect | Why it matters for inference |
| --- | --- | --- |
| CPU vs GPU | first dimension where GPU wins | small operations may not repay launch and transfer overhead |
| memory bandwidth | copy versus vector-add GB/s | weight and KV-cache traffic can limit decode |
| FP16 GEMM | largest achieved TFLOP/s | projections can use Tensor Cores efficiently at suitable shapes |
| batch sweep | `M=1` versus `M=128` rows/s and latency | continuous batching trades latency for utilization |
| Roofline | measured points versus ideal curve | helps formulate a bottleneck hypothesis |

## 11. Final reasoning challenge

The following values are hypothetical and are included only for reasoning practice:

| Workload | Illustrative result |
| --- | ---: |
| Vector addition | 240 GB/s |
| Large FP16 GEMM | 42 TFLOP/s |
| GEMM with `M=1` | 0.7 TFLOP/s |
| GEMM with `M=128` | 18 TFLOP/s |

These values would suggest that the vector-add kernel exposes substantial memory throughput, the large GEMM uses a meaningful fraction of the arithmetic ceiling, and the single-row GEMM is much less efficient than the batched version. They would not, by themselves, prove why the kernels behave that way.

<details>
<summary>Knowledge check: why can a GPU be slower for a small matrix?</summary>

GPU launch overhead, synchronization, and insufficient parallel work can dominate the useful arithmetic. The crossover depends on the CPU, GPU, libraries, clocks, and timing method.

</details>

<details>
<summary>Knowledge check: why is effective GB/s not necessarily physical DRAM bandwidth?</summary>

The calculation divides an assumed traffic count by elapsed time. It does not observe cache hits, compression, transactions, or actual DRAM counters. It is a useful comparison metric, not a direct bus measurement.

</details>

<details>
<summary>Knowledge check: what should you measure before optimizing a slow LLM decode path?</summary>

Measure end-to-end latency, prompt and generation throughput, batch shape, memory use, KV-cache behavior, kernel timings, utilization, and communication. A single GEMM result cannot represent the whole model.

</details>

## References

- [NVIDIA Tesla T4 specifications](https://www.nvidia.com/en-us/data-center/tesla-t4/)
- [PyTorch CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html)
- [PyTorch CUDA events](https://docs.pytorch.org/docs/stable/generated/torch.cuda.Event.html)
- [NVIDIA Nsight Systems](https://developer.nvidia.com/nsight-systems)
