# Module 05 — CUDA Execution Model: Threads, Blocks, Grids, and Warps

This chapter writes a first custom CUDA kernel and follows its work from a single global index to the NVIDIA T4's SMs and warps.

The central question is:

> **How does each GPU thread know which element it should calculate?**

The CUDA execution model answers that question with a hierarchy:

$$
\text{kernel} \rightarrow \text{grid} \rightarrow \text{blocks} \rightarrow \text{threads} \rightarrow \text{warps}.
$$

> **Reference environment:** Lightning AI · NVIDIA T4 · one GPU

## Learning objectives

By the end of this chapter, you should be able to:

- distinguish a kernel, thread, block, grid, warp, and SM;
- calculate a one-dimensional global thread index;
- explain why bounds checks are required;
- write and launch a simple CuPy RawKernel when CUDA is available;
- map two-dimensional thread coordinates to an array index; and
- reason about latency hiding, block size, and occupancy.

## 1. Start with independent work

Suppose:

$$
A=[1,2,3,4,5,6,7,8],\qquad
B=[10,20,30,40,50,60,70,80].
$$

We want elementwise addition:

$$
C=A+B=[11,22,33,44,55,66,77,88].
$$

On a CPU, a loop is straightforward:

```python
for i in range(8):
    C[i] = A[i] + B[i]
```

But `C[0]` does not depend on `C[1]`, and so on. The eight additions can be computed independently.

![Independent array elements become independent GPU thread work](assets/module-05/vector-add-work.svg)

*Visual checkpoint — predict which input elements Thread 5 should read before looking at the result.*

Instead of asking one thread to perform eight additions, a GPU launches multiple logical threads. Each thread needs a reliable way to calculate its own element index.

## 2. The CUDA hierarchy

CUDA does not launch threads as one unstructured list. It organizes them into **blocks**, and blocks into a **grid**.

![A kernel grid is divided into blocks and scheduled onto SMs](assets/module-05/cuda-hierarchy.svg)

| Term | Meaning |
| --- | --- |
| Kernel | A GPU function executed by many logical threads |
| Thread | One instance of the kernel with its own index and working values |
| Block | A group of threads that can cooperate through shared memory and synchronization |
| Grid | All blocks launched for one kernel call |
| Warp | A hardware scheduling group of 32 threads |
| SM | Hardware that executes resident blocks and their warps |

You choose the grid and block dimensions. The GPU decides which available SM executes each block. You normally do not manually assign Block 0 to SM 0.

## 3. The global-index formula

For a one-dimensional launch, the global element index is:

$$
i=\text{blockIdx.x}\times\text{blockDim.x}+\text{threadIdx.x}.
$$

Each component answers a different question:

- `blockIdx.x`: Which block am I in?
- `blockDim.x`: How many threads are in every block?
- `threadIdx.x`: Which thread am I inside my block?
- `i`: Which global element should I process?

### Example: 1,000 elements with 256 threads per block

Choose:

$$
\text{threads per block}=256.
$$

The grid needs:

$$
\left\lceil\frac{1000}{256}\right\rceil=4\text{ blocks}.
$$

The block ranges are:

| Block | Nominal element range |
| ---: | --- |
| 0 | 0–255 |
| 1 | 256–511 |
| 2 | 512–767 |
| 3 | 768–1,023 |

Block 3 contains 24 extra launched threads with indices 1,000–1,023. For Block 2, Thread 10:

$$
i=2\times256+10=522.
$$

That thread computes:

```cpp
C[522] = A[522] + B[522];
```

For Block 3, Thread 255, (i=1023), which is outside an array of length 1,000. Every real elementwise kernel therefore needs a bounds check.

## 4. Your first CUDA kernel

We will implement:

$$
C[i]=A[i]+B[i].
$$

CuPy's `RawKernel` lets Python compile and launch CUDA C++ source without creating a separate `.cu` project. CuPy packages are CUDA-version-specific, so install only the package compatible with the CUDA runtime in your environment.

### The kernel source

```cuda
extern "C" __global__
void vector_add(
    const float* A,
    const float* B,
    float* C,
    int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < N) {
        C[i] = A[i] + B[i];
    }
}
```

`__global__` marks a function callable as a GPU kernel. The pointer arguments refer to arrays in device memory. The index expression maps each logical thread to one element, and `if (i < N)` prevents invalid memory access from extra threads.

### Compile and launch with CuPy

```python
import cupy as cp

kernel_code = r'''
extern "C" __global__
void vector_add(
    const float* A,
    const float* B,
    float* C,
    int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        C[i] = A[i] + B[i];
    }
}
'''

vector_add = cp.RawKernel(kernel_code, "vector_add")

N = 1000
A = cp.arange(N, dtype=cp.float32)
B = cp.ones(N, dtype=cp.float32) * 10
C = cp.empty_like(A)

threads_per_block = 256
num_blocks = (N + threads_per_block - 1) // threads_per_block

vector_add(
    (num_blocks,),
    (threads_per_block,),
    (A, B, C, N),
)
cp.cuda.get_current_stream().synchronize()

print("Blocks launched:", num_blocks)
print("Threads per block:", threads_per_block)
print("Total threads:", num_blocks * threads_per_block)
print("First 10 results:", C[:10].get())
print("Correct?", bool(cp.allclose(C, A + B)))
```

Expected properties are four blocks, 256 threads per block, and 1,024 total launched threads. The result should be correct because the kernel guards the 24 extra threads.

## 5. Where warps fit

A 256-thread block contains:

$$
256/32=8\text{ warps}.
$$

![A 256-thread block contains eight 32-thread warps](assets/module-05/block-warps.svg)

Each warp executes instructions on an SM. A warp is not 32 CUDA cores permanently allocated to 32 threads. Warps are scheduled over execution resources, and the same physical units can handle instructions from many warps over time.

### Latency hiding

Suppose Warp 0 executes a global-memory load and the requested data is not immediately available. That warp may wait. Rather than leaving the entire SM idle, the scheduler can issue instructions from another ready warp.

![Ready warps can keep an SM busy while another warp waits on memory](assets/module-05/latency-hiding.svg)

This is **latency hiding**. GPUs support many resident threads not only to expose parallel arithmetic, but also to have other work ready when some warps stall. Registers and shared memory limit how many warps can reside on an SM.

## 6. Two-dimensional indexing

One-dimensional indexing is convenient for vectors. Images and matrices often read more naturally with two-dimensional coordinates.

For an array with height (H) and width (W):

$$
x=\text{blockIdx.x}\times\text{blockDim.x}+\text{threadIdx.x},
$$

$$
y=\text{blockIdx.y}\times\text{blockDim.y}+\text{threadIdx.y}.
$$

If the array is row-major, the flattened index is:

$$
i=y\times W+x.
$$

For (W=5), (x=3), and (y=2):

$$
i=2\times5+3=13.
$$

![Two-dimensional thread coordinates map to a row-major array index](assets/module-05/2d-indexing.svg)

### A 2D image kernel

```cuda
extern "C" __global__
void multiply_image(
    const float* input,
    float* output,
    int H,
    int W
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < W && y < H) {
        int index = y * W + x;
        output[index] = input[index] * 2.0f;
    }
}
```

For an (H=5,W=7) image with block dimensions `(4, 4)`, the grid dimensions are `(2, 2)`. That launches 64 threads for 35 valid pixels, so the two-dimensional bounds check is essential.

CUDA also supports three-dimensional grids and blocks. The choice between one-, two-, and three-dimensional indexing is an implementation choice shaped by the tensor layout and kernel design.

## 7. Practical experiment: compare block sizes

Now ask an engineering question: if threads per block changes from 64 to 512, does the kernel always become faster?

Block size affects the number of warps per block, scheduling, resource pressure, and how many blocks can reside on an SM. The best choice depends on the kernel and hardware.

The following CuPy benchmark uses a large vector addition. It compiles the kernel before timing and uses CUDA events:

```python
import statistics

import cupy as cp
import pandas as pd
import matplotlib.pyplot as plt

N = 8 * 1024 * 1024
A = cp.random.random(N, dtype=cp.float32)
B = cp.random.random(N, dtype=cp.float32)
C = cp.empty_like(A)

def time_kernel(block_size, repeats=50):
    grid_size = (N + block_size - 1) // block_size

    def launch():
        vector_add(
            (grid_size,),
            (block_size,),
            (A, B, C, N),
        )

    for _ in range(10):
        launch()
    cp.cuda.get_current_stream().synchronize()

    timings = []
    for _ in range(repeats):
        start = cp.cuda.Event()
        end = cp.cuda.Event()
        start.record()
        launch()
        end.record()
        end.synchronize()
        timings.append(cp.cuda.get_elapsed_time(start, end))
    return statistics.median(timings)

rows = []
for block_size in [64, 128, 256, 512]:
    elapsed_ms = time_kernel(block_size)
    bytes_moved = N * 12  # two reads and one write of 4 bytes each
    rows.append({
        "threads per block": block_size,
        "blocks": (N + block_size - 1) // block_size,
        "time ms": elapsed_ms,
        "effective GB/s": bytes_moved / (elapsed_ms / 1000) / 1e9,
    })

df = pd.DataFrame(rows)
display(df.round(3))

plt.figure(figsize=(7, 4))
plt.plot(df["threads per block"], df["effective GB/s"], marker="o")
plt.xlabel("Threads per block")
plt.ylabel("Effective GB/s")
plt.title("Vector-add throughput versus block size")
plt.grid(alpha=0.3)
plt.show()
```

For vector addition, each element requires two 4-byte reads, one 4-byte write, and one addition:

$$
\frac{1\text{ FLOP}}{12\text{ bytes}}
=0.083\text{ FLOP/byte}.
$$

That low arithmetic intensity makes the kernel primarily memory-bound. Block size may have only a modest effect once enough parallel work is available. More complex attention or reduction kernels can be more sensitive to block shape.

## 8. Occupancy and resident blocks

Suppose 100 blocks are launched on a 40-SM T4. It does not necessarily mean exactly 40 blocks execute first, followed by another 40. An SM can often host multiple resident blocks if their resource requirements fit.

For example, a hypothetical configuration might allow two blocks per SM, giving 80 resident blocks at once. If registers or shared memory are high, perhaps only one block fits per SM.

**Occupancy** is the fraction of the maximum supported resident warps that are active on an SM. It is not the same as percentage GPU utilization, and higher occupancy does not automatically mean faster execution.

The useful mental model is:

$$
\text{More resident warps}
\Rightarrow\text{more opportunities to hide latency},
$$

but only until bandwidth or execution resources become the real limit.

## 9. Connection to vLLM

Different inference operations need different indexing and scheduling strategies:

| Operation | How CUDA indexing helps |
| --- | --- |
| Elementwise activation | Threads process different tensor elements |
| Layer normalization | Thread groups cooperate on reductions and normalization |
| GEMM | Blocks and warps work on different matrix tiles |
| Attention | Thread groups process query/key/value tiles |
| KV-cache operations | Kernels compute locations and transform cached data |
| Sampling | Threads participate in token-selection operations |

These kernels have different optimal block sizes, memory-access patterns, and resource demands. When an inference optimization mentions more warps, fewer blocks, higher occupancy, or better coalescing, the CUDA hierarchy gives you the vocabulary to understand the trade-off.

## 10. Mental model and knowledge check

1. A **kernel** is a GPU function launched over many logical threads.
2. Threads are grouped into **blocks**; blocks form a **grid**.
3. A common one-dimensional index is `blockIdx.x * blockDim.x + threadIdx.x`.
4. Each block is scheduled onto an SM, and its threads form 32-thread **warps**.
5. Bounds checks protect arrays from extra threads in the final block.
6. Block size, resource limits, latency hiding, and memory access all influence performance.

<details>
<summary>What is the global index of Block 3, Thread 10 with 256 threads per block?</summary>

(3\times256+10=778).

</details>

<details>
<summary>How many warps are in a 256-thread block?</summary>

Eight, because (256/32=8).

</details>

<details>
<summary>Why does a kernel check <code>if (i &lt; N)</code>?</summary>

The final block may contain extra launched threads. The check prevents those threads from reading or writing outside the valid arrays.

</details>

<details>
<summary>What can an SM scheduler do while one warp waits for memory?</summary>

It can issue instructions from another ready resident warp, hiding part of the memory latency.

</details>

## References

- [NVIDIA — CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html)
- [NVIDIA — Writing CUDA Kernels](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html)
- [CuPy — User-Defined CUDA Kernels](https://docs.cupy.dev/en/stable/user_guide/kernel.html)
- [NVIDIA — CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)

