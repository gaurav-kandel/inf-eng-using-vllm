# Module 04 — Matrix Multiplication on GPUs: FLOPs, GEMM, and Tiling

Matrix multiplication is one of the central operations in deep learning. This chapter connects its simple mathematics to the GPU techniques that make it fast: regular parallel work, tiled data reuse, on-chip storage, and Tensor Core instructions.

The core idea is:

> **Tiling changes how a matrix product is computed, not what mathematical result it produces. It makes the data reuse visible to the hardware.**

> **Reference environment:** Lightning AI · NVIDIA T4 · one GPU

## Learning objectives

By the end of this chapter, you should be able to:

- calculate the dimensions and FLOPs of a GEMM;
- explain why output cells can be computed independently;
- show how tiling reduces redundant input loads;
- reason about tile size, shared memory, registers, and Tensor Cores; and
- connect matrix shape to LLM prefill, decode, batching, and throughput.

## 1. Why matrix multiplication matters

Imagine an LLM with hidden dimension 4,096. One token has a representation (X\in\mathbb{R}^{1\times4096}). A learned weight matrix transforms it into another representation:

$$
W\in\mathbb{R}^{4096\times4096},\qquad Y=XW.
$$

The same operation appears throughout a Transformer:

- query, key, and value projections;
- attention output projections;
- feed-forward network projections; and
- vocabulary or output projections.

An inference engineer needs to understand GEMM because changing its execution can dramatically affect speed without changing the model itself.

## 2. Matrix multiplication with four numbers

Start with two small matrices:

$$
A=\begin{bmatrix}1&2\\3&4\end{bmatrix},\qquad
B=\begin{bmatrix}5&6\\7&8\end{bmatrix}.
$$

The first output element uses the first row of (A) and first column of (B):

$$
C_{0,0}=1\times5+2\times7=19.
$$

The complete product is:

$$
C=AB=\begin{bmatrix}19&22\\43&50\end{bmatrix}.
$$

Every output cell can be calculated independently of the other output cells. That independence is the source of GPU parallelism: different threads or groups of threads can work on different output cells.

![Each output cell combines one row of A with one column of B](assets/module-04/matrix-product.svg)

*Visual checkpoint — predict the inputs needed for (C_{1,0}) before looking at the answer: row 1 of (A) and column 0 of (B).* 

## 3. GEMM: the (M), (N), and (K) dimensions

A general matrix multiplication is written:

$$
A_{M\times K}B_{K\times N}=C_{M\times N}.
$$

| Dimension | Meaning in a Transformer projection |
| --- | --- |
| (M) | Rows of (A), often token positions processed together |
| (K) | Input feature or hidden dimension |
| (N) | Output feature dimension |

For 128 token positions and a 4,096-dimensional projection:

$$
A_{128\times4096}B_{4096\times4096}=C_{128\times4096}.
$$

The approximate arithmetic work is:

$$
\text{FLOPs}=2MKN.
$$

The factor of two counts one multiplication and one addition for each multiply–accumulate pair. For the example:

$$
2\times128\times4096\times4096
=4{,}294{,}967{,}296\text{ FLOPs}
\approx4.295\text{ GFLOPs}.
$$

### Prefill and decode have different (M)

During prefill, (M) can be hundreds or thousands of prompt tokens. During single-request decoding, (M) may be one for a particular projection. The weight matrix is the same, but the amount of independent work and opportunity for reuse is very different.

## 4. The naive matrix-multiplication algorithm

The direct three-loop algorithm is:

```python
for i in range(M):
    for j in range(N):
        total = 0.0
        for k in range(K):
            total += A[i, k] * B[k, j]
        C[i, j] = total
```

This produces the correct result. But if a GPU implementation maps one thread directly to one output element, many threads may request the same input values repeatedly.

For example, output values in one row reuse values from that row of (A). Output values in one column reuse values from that column of (B). Caches can sometimes provide reuse, but an unstructured access pattern can still consume substantial memory bandwidth.

That leads to the central optimization: **tiling**.

## 5. Tiling: smaller reusable pieces

Instead of handling a whole matrix at once, divide the output into smaller rectangular tiles. A block of threads cooperates on one output tile while loading smaller pieces of (A) and (B).

![A tiled GEMM loads input tiles, reuses them, and accumulates an output tile](assets/module-04/gemm-tiling.svg)

Imagine multiplying two 4×4 matrices and computing a 2×2 output tile at a time. A tile is processed in chunks along the (K) dimension:

1. Choose an output tile, such as 2×2 or 64×64.
2. Load the corresponding (A) and (B) fragments.
3. Place reusable values in registers or shared memory.
4. Perform multiply–accumulate operations for the tile.
5. Move to the next (K)-chunk and accumulate again.
6. Write the completed output tile.

This is a simplified algorithm. Optimized libraries also use pipelining, register tiling, carefully arranged shared-memory layouts, warp-level instructions, and Tensor Core operations.

## 6. How tiling saves input loads

Suppose we calculate a 2×2 output tile with (K=2).

### Naive logical loads

Calculate the four outputs independently. Each output uses two values from (A) and two from (B):

$$
4\text{ outputs}\times(2\text{ values from }A+2\text{ values from }B)=16
$$

logical operand reads.

### Tiled logical loads

Load a 2×2 tile from (A) and a 2×2 tile from (B), then reuse them:

$$
4\text{ values from }A+4\text{ values from }B=8
$$

logical input loads into reusable storage.

The arithmetic remains:

$$
2\times2\times2\times2=16\text{ FLOPs}.
$$

Tiling does not reduce the fundamental number of multiplications and additions. It primarily improves data reuse and memory-access efficiency.

> **Qualification:** “16 logical reads” does not necessarily mean 16 separate VRAM transactions. Hardware caches may already reuse some data. Explicit tiling gives the kernel a more predictable reuse pattern.

### Why not use enormous tiles?

An enormous 1,024×1,024 tile sounds attractive because it could reuse much of the input, but it would not fit comfortably in limited on-chip resources. Oversized tiles can:

- exceed shared-memory capacity;
- increase per-thread register use;
- reduce the number of resident blocks on an SM; and
- waste computation for irregular matrix shapes.

The goal is not the largest tile. It is the best balance between reuse, parallelism, and on-chip resource consumption.

## 7. Tensor Cores in a GEMM pipeline

![A GEMM moves from VRAM tiles to on-chip reuse and specialized execution](assets/module-04/gemm-execution-flow.svg)

A high-performance GEMM typically combines:

1. global-memory reads for input tiles;
2. on-chip storage and data reuse;
3. Tensor Core matrix instructions where shapes and dtypes are compatible;
4. accumulation of partial results; and
5. writes of completed output tiles.

When you run:

```python
C = torch.mm(A, B)
```

PyTorch normally dispatches to an optimized backend such as cuBLAS on an NVIDIA GPU. You benefit from tiled kernels and Tensor Core paths without manually writing tile loads or matrix instructions.

The T4 supports FP16 Tensor Core operations. Dimensions aligned to efficient hardware shapes often perform better, although modern libraries can handle many irregular dimensions with varying efficiency.

## 8. Practical lab

The first experiment exposes the algorithm with NumPy. The next experiments measure optimized GPU kernels with CUDA events. The companion notebook uses CPU-safe defaults and skips CUDA-only measurements when no GPU is available.

### Experiment 1 — build a tiled matrix multiplication

This is an educational Python implementation, not a performance-optimized GPU kernel. It makes the tile and (K)-chunk structure visible:

```python
import numpy as np

A = np.arange(1, 17).reshape(4, 4)
B = np.arange(17, 33).reshape(4, 4)
M, K = A.shape
_, N = B.shape
TILE = 2
C = np.zeros((M, N), dtype=np.int64)

for row in range(0, M, TILE):
    for col in range(0, N, TILE):
        accumulator = np.zeros((TILE, TILE), dtype=np.int64)

        for k in range(0, K, TILE):
            a_tile = A[row:row + TILE, k:k + TILE]
            b_tile = B[k:k + TILE, col:col + TILE]
            accumulator += a_tile @ b_tile

            if row == 0 and col == 0:
                print(f"K chunk {k}:{k + TILE}")
                print("A tile:\n", a_tile)
                print("B tile:\n", b_tile)
                print("Partial output:\n", accumulator)
                print()

        C[row:row + TILE, col:col + TILE] = accumulator

print("Tiled result:\n", C)
print("NumPy result:\n", A @ B)
print("Correct?", np.array_equal(C, A @ B))
```

For the top-left 2×2 output tile, the accumulator combines two (K)-chunks:

$$
C_{\text{tile}}
=A_{0:2,0:2}B_{0:2,0:2}
+A_{0:2,2:4}B_{2:4,0:2}.
$$

The accumulator holds partial results until all chunks along (K) have been processed. On a GPU, the same principle is implemented using thread blocks, registers, shared memory, synchronization, and specialized matrix instructions.

### Experiment 2 — measure FP16 GEMM throughput

CUDA events measure device execution rather than only Python dispatch:

```python
import statistics
import torch

assert torch.cuda.is_available(), "Select a GPU-backed environment."
print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)

def gpu_benchmark(fn, warmup=10, repeats=30):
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
```

Now vary square matrix size. Reuse output storage to keep repeated allocation out of the timed region:

```python
import pandas as pd
import matplotlib.pyplot as plt

sizes = [256, 512, 1024, 2048, 4096]
results = []

for N in sizes:
    A = torch.randn(N, N, device="cuda", dtype=torch.float16)
    B = torch.randn(N, N, device="cuda", dtype=torch.float16)
    C = torch.empty_like(A)
    elapsed_ms = gpu_benchmark(lambda: torch.mm(A, B, out=C))
    flops = 2 * N**3
    tflops = flops / (elapsed_ms / 1000) / 1e12
    results.append({
        "N": N,
        "Time ms": elapsed_ms,
        "GFLOPs": flops / 1e9,
        "Achieved TFLOP/s": tflops,
    })
    del A, B, C

df = pd.DataFrame(results)
display(df.round(3))

plt.figure(figsize=(8, 4))
plt.plot(df["N"], df["Achieved TFLOP/s"], marker="o")
plt.xlabel("Square matrix dimension")
plt.ylabel("Achieved TFLOP/s")
plt.title("FP16 GEMM throughput on NVIDIA T4")
plt.grid(alpha=0.3)
plt.show()
```

For a hypothetical 2,048×2,048 GEMM taking 1 ms:

$$
2\times2048^3=17.18\text{ billion FLOPs},
$$

so:

$$
\text{TFLOP/s}
=\frac{17.18\times10^9}{0.001\times10^{12}}
\approx17.18.
$$

Those numbers are illustrative, not measured T4 results. As matrix size increases, achieved throughput may improve because fixed overhead becomes less important and optimized kernels find more reuse. Scaling is not guaranteed to be smooth; libraries may choose different kernels for different shapes.

### Experiment 3 — connect GEMM shape to prefill and decode

Use one large weight matrix and vary the number of input rows (M):

```python
import pandas as pd

K = 4096
N = 4096
W = torch.randn(K, N, device="cuda", dtype=torch.float16)
rows = []

for M in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]:
    X = torch.randn(M, K, device="cuda", dtype=torch.float16)
    Y = torch.empty(M, N, device="cuda", dtype=torch.float16)
    ms = gpu_benchmark(
        lambda: torch.mm(X, W, out=Y),
        warmup=15,
        repeats=40,
    )
    flops = 2 * M * K * N
    rows.append({
        "M (rows)": M,
        "Latency ms": ms,
        "Rows/s": M / (ms / 1000),
        "TFLOP/s": flops / (ms / 1000) / 1e12,
    })

df = pd.DataFrame(rows)
display(df.round(3))
```

The weight matrix stays the same while the number of rows grows. With more rows, the GPU may make better use of parallelism, Tensor Cores, and data reuse. Achieved throughput may improve across part of the range, although it need not be monotonic.

## 9. GEMM calculator

For dimensions (M), (K), and (N):

$$
\text{FLOPs}=2MKN.
$$

If FP16 inputs and outputs are read once and written once, an idealized visible-tensor traffic estimate is:

$$
\text{bytes}
=2\left(MK+KN+MN\right)\times2.
$$

The first factor of two counts the input and output tensors; the second factor is two bytes per FP16 element. Real kernels may move more data, reuse values through caches, and allocate workspace, so this is not a measured DRAM traffic count.

Try changing (M) from 1 to 128 while leaving (K) and (N) unchanged. FLOPs grow with (M), while the weight matrix (K\times N) stays the same. That is the mathematical reason reuse becomes increasingly valuable.

## 10. Connection to vLLM

| Situation | GPU operation | Engineering implication |
| --- | --- | --- |
| One request generates one token | Small-(M) linear projections | Weight traffic and limited parallelism can bottleneck |
| Multiple requests decode together | Larger batched matrix operations | More opportunity to reuse weights and increase throughput |
| A long prompt is processed | Larger matrix operations | More potential for efficient GPU compute and Tensor Core use |

This is one reason vLLM uses continuous batching: it combines compatible work instead of always executing every request independently.

Optimized attention algorithms such as FlashAttention use tiling and carefully managed on-chip memory to avoid unnecessary movement of large intermediate tensors. The same principle appears here: organize the computation around efficient data movement and reuse.

## 11. Mental model and knowledge check

Remember these four points:

- **GEMM** means General Matrix Multiplication, usually written (A_{M\times K}B_{K\times N}=C_{M\times N}).
- The arithmetic is approximately (2MKN) FLOPs.
- **Tiling** divides computation into chunks so input data can be reused in registers, shared memory, and caches.
- **Tensor Cores** accelerate compatible matrix operations; shapes, memory access, tile sizes, and precision all affect performance.

<details>
<summary>What is the primary benefit of tiling matrix multiplication?</summary>

It improves data reuse and can reduce expensive memory traffic. It does not change the mathematical result or remove the fundamental multiply–accumulate work.

</details>

<details>
<summary>In a GEMM with M=128, K=4096, and N=4096, what does M usually represent?</summary>

The number of rows processed together—often token positions in a Transformer projection.

</details>

<details>
<summary>Why not always use the largest possible output tile?</summary>

Registers and shared memory are limited. Oversized tiles can reduce the number of resident blocks, increase resource pressure, and waste work for irregular shapes.

</details>

## References

- [NVIDIA — Matrix Multiplication Background Guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html)
- [NVIDIA — CUDA Best Practices: Matrix Multiplication](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
- [NVIDIA — cuBLAS Documentation](https://docs.nvidia.com/cuda/cublas/)
- [FlashAttention: Fast and Memory-Efficient Exact Attention](https://arxiv.org/abs/2205.14135)

