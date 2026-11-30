# Inference Engineering with vLLM

A visual, module-by-module handbook for LLM inference engineering, GPU systems, and serving with vLLM in mind.

Each chapter combines fundamentals, worked calculations, visual diagrams, and practical notebook experiments. The material builds from GPU workload shape and hardware architecture toward memory behavior, Transformer execution, KV-cache management, batching, scheduling, and the design choices behind high-throughput vLLM serving.

![Continuous batching in Batash: requests enter, share a token budget, and release KV blocks as they finish](docs/assets/module-21/continuous-batch-timeline.svg)

*The serving batch changes every iteration while request state and KV-cache capacity persist.*

## Repository layout

```text
docs/NN-topic.md                 Learner-facing chapter
docs/assets/module-NN/           Module-specific diagrams and visuals
notebooks/NN-topic.ipynb         Companion practical notebook
```

The module number and topic slug are kept consistent across the chapter, asset directory, and notebook.

## Current topics

| Module | Topic |
| --- | --- |
| 01 | CPU versus GPU and parallel computing |
| 02 | GPU architecture: SMs, CUDA cores, Tensor Cores, and warps |
| 03 | GPU memory hierarchy, bandwidth, and KV-cache sizing |
| 04 | Matrix multiplication, GEMM, and tiling |
| 05 | CUDA execution model: threads, blocks, and warps |
| 06 | GPU bottlenecks and the Roofline model |
| 07 | Choosing GPUs for inference workloads |
| 08 | GPU benchmarking methodology |
| 09 | The LLM inference lifecycle |
| 10 | Transformer forward-pass shapes and FLOPs |
| 11 | Prefill, decode, continuous batching, and scheduling |
| 17 | vLLM serving concepts and paged KV cache |
| 18 | vLLM V1 engine architecture |
| 19 | PagedAttention and logical-to-physical KV blocks |
| 20 | KV-cache reuse, eviction, and preemption |
| 21 | Continuous batching and pending-token accounting |
| 22 | Scheduler internals, allocation failure, and preemption |
| 23 | Chunked prefill and automatic prefix caching |

## Using the material

The Markdown chapters can be read independently. The notebooks use CPU-safe defaults where possible and select CUDA automatically when a compatible GPU is available.

Typical notebook dependencies are:

```bash
python -m pip install torch numpy pandas matplotlib
```

Some experiments are specifically designed for an NVIDIA T4 and will skip or require CUDA when the relevant device is unavailable. Benchmark numbers are environment-dependent; use the notebooks to measure your own hardware.

## Batash: the tiny vLLM learning engine

The ideas from modules 18–23 are also packaged as a small CPU-only simulator
under [`batash/`](batash/). Batash combines the schedule → execute → update
loop, continuous batching, chunked/decode-first scheduling, paged
logical-to-physical KV blocks, prefix reuse, eviction, and recompute
preemption without requiring a model, GPU, or PyTorch.

Run the demo from the repository root:

```bash
python -m batash
```

See [`batash/README.md`](batash/README.md) for the learning map and extension
points for future modules.

## Learning approach

The chapters emphasize:

- workload shape: latency, throughput, and parallelism;
- execution structure: threads, warps, blocks, and SMs;
- data movement: registers, shared memory, caches, VRAM, and host memory;
- GEMM arithmetic, tiling, and Tensor Core compatibility; and
- the connection between these fundamentals and vLLM concerns such as prefill, decoding, batching, scheduling, and KV caching.

## Contributing a module

For a new or updated module:

1. Keep the chapter self-contained and learner-facing.
2. Repair flattened code, equations, tables, captions, and image references.
3. Add explanatory visuals under `docs/assets/module-NN/`.
4. Add or update the matching notebook under `notebooks/`.
5. Validate Markdown structure, Python syntax, notebook JSON, image paths, and SVG assets.

See [AGENTS.md](AGENTS.md) for the full repository playbook.
