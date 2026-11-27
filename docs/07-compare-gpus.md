# Module 07 — GPU Hardware: T4, A100, H100, and Choosing the Right GPU

Choosing an accelerator is a workload and economics decision, not a contest to find the largest TFLOP number. A small embedding model at modest traffic may be well served by a T4, while a large model with long contexts and strict latency targets may justify A100- or H100-class hardware.

This chapter compares representative T4, A100 80 GB SXM, and H100 80 GB SXM configurations through the dimensions that matter for inference: memory capacity, bandwidth, precision support, communication, workload fit, and cost per useful token.

> **Reference environment:** Lightning AI · NVIDIA T4 · up to three GPUs

## Learning objectives

By the end of this chapter, you should be able to:

- compare accelerator specifications without mixing incompatible variants;
- estimate whether model weights fit before considering performance;
- connect memory bandwidth and precision support to inference behavior;
- distinguish data, tensor, and pipeline parallelism; and
- compare GPU choices using achieved throughput and cost per token.

## 1. Three representative GPUs

| GPU | Generation | Useful mental model |
| --- | --- | --- |
| NVIDIA T4 | Turing | Efficient, modest-capacity accelerator for learning, smaller models, and supported FP16/INT8 work |
| NVIDIA A100 | Ampere | Large-memory, high-bandwidth accelerator with BF16 and TF32 Tensor Core support |
| NVIDIA H100 | Hopper | Higher-bandwidth accelerator with FP8 Transformer Engine and advanced communication features |

These are representative configurations, not the entire accelerator market. Variant details matter: PCIe and SXM versions can have different memory bandwidth, interconnects, and power limits.

![Representative T4, A100, and H100 hardware capabilities](assets/module-07/gpu-comparison.svg)

*The comparison emphasizes architectural capability. It is not a benchmark prediction for every model or software stack.*

## 2. Specifications that actually matter

To avoid mixing variants, use T4 PCIe, A100 80 GB SXM, and H100 80 GB SXM as the reference points:

| Specification | T4 PCIe | A100 80 GB SXM | H100 80 GB SXM |
| --- | ---: | ---: | ---: |
| Architecture | Turing | Ampere | Hopper |
| Compute capability | 7.5 | 8.0 | 9.0 |
| GPU memory | 16 GB | 80 GB | 80 GB |
| Memory type | GDDR6 | HBM2e | HBM3 |
| Nominal memory bandwidth | ~320 GB/s | ~2,039 GB/s | ~3,350 GB/s |
| FP16 Tensor Core peak* | ~65 TFLOP/s | ~312 TFLOP/s | ~989 TFLOP/s |
| Native BF16 Tensor Cores | No | Yes | Yes |
| Native FP8 Tensor Cores | No | No | Yes |

\*Published dense or unsparsified mixed-precision peak figures; accumulation modes and hardware conventions differ. H100 figures that include structured sparsity should not be compared directly with dense peaks.

The H100 SXM has approximately 10.5 times the nominal external memory bandwidth of the T4. That does not mean an LLM generates tokens 10.5 times faster; it explains why the H100 can feed larger workloads more effectively.

## 3. First question: will the model fit?

Before thinking about TFLOPs, estimate weight storage.

For a 7-billion-parameter model with unquantized FP16 weights:

$$
7\times10^9\times2\text{ bytes}
=14\text{ GB}\approx13.0\text{ GiB}.
$$

![A 7B FP16 model leaves very different amounts of planning headroom across GPUs](assets/module-07/model-fit.svg)

The weights alone fit below a T4's nominal 16 GB, but that does not make the deployment practical. The runtime also needs KV cache, activations, CUDA allocations, temporary workspace, and allocator headroom. A 7B FP16 model can consume nearly all of a T4 before useful concurrency is available.

### INT4 estimate

If each weight uses exactly four bits:

$$
7\times10^9\times\frac{4}{8}=3.5\text{ GB}.
$$

Real quantized models need scales, grouping metadata, and sometimes unquantized layers, so actual storage is higher. Still, quantization can determine whether a model fits at all—not merely how fast it runs.

## 4. Weight-memory calculator

The idealized weight estimate is:

$$
\text{weight bytes}
=\text{parameters}\times\frac{\text{bits per weight}}{8}.
$$

| Model | FP16 weights | INT8 ideal | INT4 ideal |
| ---: | ---: | ---: | ---: |
| 0.5B | 0.93 GiB | 0.47 GiB | 0.23 GiB |
| 1B | 1.86 GiB | 0.93 GiB | 0.47 GiB |
| 3B | 5.59 GiB | 2.79 GiB | 1.40 GiB |
| 7B | 13.04 GiB | 6.52 GiB | 3.26 GiB |
| 13B | 24.21 GiB | 12.11 GiB | 6.05 GiB |

These are weight-only estimates. Planning must additionally include architecture, quantization metadata, KV-cache requirements, concurrency, and serving-framework overhead.

> **T4 caution:** An INT4 format does not automatically guarantee fast inference. The backend and kernels must support that quantization format efficiently on compute capability 7.5.

## 5. If the model fits but is slow

Reuse the bandwidth intuition from the previous chapter. Imagine a simplified 7B FP16 model whose weights require 14 GB, and suppose a single decode step streams approximately that amount of weight data.

$$
t=\frac{\text{weight bytes}}{\text{memory bandwidth}}.
$$

| GPU | Nominal bandwidth | Idealized 14 GB transfer time |
| --- | ---: | ---: |
| T4 | 320 GB/s | 43.75 ms |
| A100 80 GB SXM | 2,039 GB/s | 6.87 ms |
| H100 80 GB SXM | 3,350 GB/s | 4.18 ms |

These are illustrative transfer-time estimates, not per-token latency measurements. They ignore computation, cache hits, attention, KV-cache access, kernel overhead, and the fact that real kernels may not sustain peak bandwidth.

The progression still reveals an important capability difference: newer accelerators provide not only more arithmetic throughput but also much greater bandwidth for streaming large model weights.

Actual inference ratios differ because prefill, decode, batching, sequence length, kernels, and supported precisions all change the workload.

## 6. Precision compatibility

| Format | T4 | A100 | H100 |
| --- | --- | --- | --- |
| FP32 | Supported | Supported | Supported |
| FP16 Tensor Core | Yes | Yes | Yes |
| BF16 Tensor Core | No | Yes | Yes |
| TF32 Tensor Core | No | Yes | Yes |
| FP8 Tensor Core | No | No | Yes |
| INT8 Tensor Core | Yes | Yes | Yes |

These are native hardware capabilities, not promises that every model or backend supports every format.

### FP16 versus BF16

Both use two bytes per value but represent numbers differently:

- FP16 has more precision bits but a relatively limited exponent range.
- BF16 has a wider exponent range and is convenient for many deep-learning workloads.

The T4 has no native BF16 Tensor Core path. A configuration using `torch.bfloat16` should therefore be checked for actual execution behavior rather than copied from an A100 or H100 setup.

### H100 and FP8

H100 adds FP8 Tensor Core acceleration and Transformer Engine features that can use lower precision with scaling for supported operations. FP8 is not a universal switch: the model, scaling strategy, calibration, and inference backend must support it.

## 7. One GPU or three?

Three T4 GPUs do not create one shared 48 GB VRAM device.

![Three T4s provide distributed aggregate memory, not one shared pool](assets/module-07/multi-gpu-memory.svg)

Each GPU owns its 16 GB memory. The total is 48 GB aggregate, distributed across separate memory spaces, with communication between devices.

### Data parallelism: three model replicas

Each T4 stores a copy of a model that fits in 16 GB and serves its own request batch. If one replica serves 20 requests per second at the required latency, three replicas may serve substantially more total traffic when demand is available.

This is not guaranteed to be exactly 60 requests per second because request distribution, CPU work, networking, and synchronization add overhead.

**Best for:** increasing independent request capacity when the model fits on one GPU.

### Tensor parallelism: split model computation

Split selected weight matrices across GPUs. For example:

$$
W=[W_0,W_1].
$$

Each GPU computes part of the operation, and partial results may need to be exchanged or combined.

**Best for:** models too large for one GPU or cases where the compute benefit outweighs communication overhead.

### Pipeline parallelism: split layers

For a 24-layer Transformer, one possible arrangement is:

- GPU 0: layers 1–8;
- GPU 1: layers 9–16; and
- GPU 2: layers 17–24.

Intermediate hidden states move between GPUs. This can fit a larger model, but pipeline idle time and inter-GPU communication can reduce utilization.

### Inspect the actual topology

Do not assume the GPUs have NVLink. Cloud machines can connect devices through PCIe or other paths. `nvidia-smi topo -m` reveals topology labels for the current machine; those labels describe paths, not direct bandwidth measurements.

## 8. Practical experiments

The notebook uses CPU-safe calculators and optional CUDA measurements. The CUDA cells below assume a GPU-backed environment.

### Experiment 1 — inspect GPU hardware and topology

```python
import subprocess
import torch

assert torch.cuda.is_available(), "Select a GPU-backed environment."
print("PyTorch:", torch.__version__)
print("CUDA runtime:", torch.version.cuda)
print("Visible GPUs:", torch.cuda.device_count())

for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    print(f"\nGPU {i}: {props.name}")
    print("Compute capability:", f"{props.major}.{props.minor}")
    print("SMs:", props.multi_processor_count)
    print("VRAM (GiB):", round(props.total_memory / 2**30, 2))

print("\nHardware information:")
subprocess.run(["nvidia-smi"], check=True)
print("\nGPU interconnect topology:")
subprocess.run(["nvidia-smi", "topo", "-m"], check=False)
```

On a T4, expect compute capability 7.5 and approximately 16 GiB of memory. If three GPUs are visible, examine the connectivity matrix before assuming tensor-parallel communication will be cheap.

### Experiment 2 — estimate model fit across precisions

```python
def estimate_weight_memory(params_billions, bits_per_weight):
    bytes_required = params_billions * 1e9 * bits_per_weight / 8
    return {
        "GB": bytes_required / 1e9,
        "GiB": bytes_required / 2**30,
    }

for model in [0.5, 1, 3, 7, 13]:
    print(f"\nModel: {model}B parameters")
    for bits in [16, 8, 4]:
        memory = estimate_weight_memory(model, bits)
        print(f"  {bits:2d}-bit weights: {memory['GiB']:.2f} GiB")
```

Try a 3B, 7B, and 13B model. A smaller model may provide better user experience on constrained hardware because it leaves room for KV cache, larger contexts, and concurrency.

### Experiment 3 — compare measured workload classes

```python
import statistics
import torch

assert torch.cuda.is_available()

def bench_cuda(fn, warmup=15, repeats=40):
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

# Memory-heavy vector addition.
n = 32 * 1024 * 1024
a = torch.randn(n, device="cuda", dtype=torch.float32)
b = torch.randn(n, device="cuda", dtype=torch.float32)
c = torch.empty_like(a)
vector_ms = bench_cuda(lambda: torch.add(a, b, out=c))
nominal_bytes = 3 * n * 4
effective_gbs = nominal_bytes / (vector_ms / 1000) / 1e9

del a, b, c

# Compute-heavy FP16 matrix multiplication.
dim = 4096
A = torch.randn(dim, dim, device="cuda", dtype=torch.float16)
B = torch.randn(dim, dim, device="cuda", dtype=torch.float16)
C = torch.empty_like(A)
gemm_ms = bench_cuda(lambda: torch.mm(A, B, out=C))
flops = 2 * dim**3
achieved_tflops = flops / (gemm_ms / 1000) / 1e12

print("GPU:", torch.cuda.get_device_name(0))
print(f"Vector addition: {vector_ms:.3f} ms, {effective_gbs:.1f} GB/s nominal")
print(f"FP16 GEMM: {gemm_ms:.3f} ms, {achieved_tflops:.2f} TFLOP/s")
```

Compare the measurements with the published T4 ceilings, while remembering that vector addition uses FP32 scalar arithmetic and GEMM may use FP16 Tensor Cores. Effective nominal bandwidth is not the same as a physical GDDR6 transaction measurement.

## 9. A practical decision guide

![Choose hardware by fit, performance, compatibility, and economics](assets/module-07/hardware-decision-guide.svg)

| Scenario | Reasonable starting point | What to measure |
| --- | --- | --- |
| 300M embedding model at modest traffic | T4 may be sufficient | Batch size, end-to-end latency, throughput |
| 1B–3B chatbot | One T4 with supported FP16 or quantization | TTFT, output tokens/s, KV-cache memory |
| Larger model with long contexts | A100/H100-class memory and bandwidth | Model fit, context length, concurrency, bandwidth behavior |
| High-throughput production serving | H100 may be attractive | Cost per useful token, latency targets, utilization, kernel support |

The final choice should be based on achieved latency, throughput, reliability, and cost—not peak specifications alone.

### Cost per million output tokens

For a GPU cost (C) dollars per hour and sustained useful output rate (R) tokens per second:

$$
\text{cost per million tokens}
=\frac{C}{R\times3600}\times10^6.
$$

If GPU A costs $0.50/hour and produces 100 useful output tokens/s:

$$
\frac{0.50}{100\times3600}\times10^6
\approx\$1.39.
$$

If GPU B costs $2/hour but produces 600 tokens/s:

$$
\frac{2}{600\times3600}\times10^6
\approx\$0.93.
$$

GPU B costs four times more per hour but is cheaper per output token under these hypothetical assumptions. Real capacity planning must also consider utilization, idle time, prompt-processing cost, reliability, and latency targets.

## 10. Mental model and knowledge check

When choosing an inference GPU, ask:

1. **Capacity:** Can weights, KV cache, and runtime allocations fit?
2. **Bandwidth:** Can required data move quickly enough?
3. **Compute:** Is arithmetic throughput sufficient for the workload?
4. **Compatibility:** Does the GPU support the precision and kernels required?
5. **Economics:** What are achieved latency, throughput, and cost per useful inference?

<details>
<summary>How much storage do 7B FP16 weights require?</summary>

Approximately 14 GB decimal, or 13.0 GiB, before runtime overhead and KV cache.

</details>

<details>
<summary>What happens when three T4 GPUs are used?</summary>

Each GPU retains its own 16 GB memory space. The system has 48 GB aggregate memory, not one automatically shared 48 GB pool.

</details>

<details>
<summary>Why can a more expensive GPU be cheaper per token?</summary>

Its higher useful throughput can outweigh its higher hourly price when cost is normalized by completed output tokens.

</details>

## References

- [NVIDIA T4 specifications](https://www.nvidia.com/en-us/data-center/tesla-t4/)
- [NVIDIA A100 specifications](https://www.nvidia.com/en-us/data-center/a100/)
- [NVIDIA H100 specifications](https://www.nvidia.com/en-us/data-center/h100/)
- [NVIDIA CUDA compute capabilities](https://developer.nvidia.com/cuda/gpus)
- [NVIDIA CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)

Check the exact product variant and software support before turning a published specification into a capacity or performance promise.
