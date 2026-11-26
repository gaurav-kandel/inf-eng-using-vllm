# Training Models Primer

A visual, module-by-module handbook for deep-learning training engineering, GPU systems, and LLM inference.

Each chapter combines fundamentals, worked calculations, visual diagrams, and practical notebook experiments. The material is designed to build from GPU workload shape and hardware architecture toward memory behavior, matrix multiplication, and inference-engine design.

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

## Using the material

The Markdown chapters can be read independently. The notebooks use CPU-safe defaults where possible and select CUDA automatically when a compatible GPU is available.

Typical notebook dependencies are:

```bash
python -m pip install torch numpy pandas matplotlib
```

Some experiments are specifically designed for an NVIDIA T4 and will skip or require CUDA when the relevant device is unavailable. Benchmark numbers are environment-dependent; use the notebooks to measure your own hardware.

## Learning approach

The chapters emphasize:

- workload shape: latency, throughput, and parallelism;
- execution structure: threads, warps, blocks, and SMs;
- data movement: registers, shared memory, caches, VRAM, and host memory;
- GEMM arithmetic, tiling, and Tensor Core compatibility; and
- the connection between these fundamentals and LLM prefill, decoding, batching, and KV caching.

## Contributing a module

For a new or updated module:

1. Keep the chapter self-contained and learner-facing.
2. Repair flattened code, equations, tables, captions, and image references.
3. Add explanatory visuals under `docs/assets/module-NN/`.
4. Add or update the matching notebook under `notebooks/`.
5. Validate Markdown structure, Python syntax, notebook JSON, image paths, and SVG assets.

See [AGENTS.md](AGENTS.md) for the full repository playbook.
