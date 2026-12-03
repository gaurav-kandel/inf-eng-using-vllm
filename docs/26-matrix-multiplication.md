# Module 26 — Matrix Multiplication: Naive and Tiled CUDA Kernels

Matrix multiplication powers Transformer projections. This chapter starts with one CUDA thread per output element, then uses shared memory so threads in a block can reuse input values. The arithmetic stays the same; the location and frequency of loads change.

**Central idea:** a tile of output values reuses a tile from each input. Cooperative loading can reduce redundant global-memory requests, but synchronization and hardware limits determine the measured benefit.

## 1. Map the mathematics to threads

For $A:[M,K]$ and $B:[K,N]$, the result has shape $C:[M,N]$, with

$$C_{i,j}=\sum_{k=0}^{K-1} A_{i,k}B_{k,j}.$$

For example,

$$
A=\begin{bmatrix}1&2\\3&4\end{bmatrix},\quad
B=\begin{bmatrix}5&6\\7&8\end{bmatrix},\quad
C=\begin{bmatrix}19&22\\43&50\end{bmatrix}.
$$

The first result is $C_{0,0}=1\cdot5+2\cdot7=19$. To compute any $C_{i,j}$, pair row $i$ of A with column $j$ of B, multiply corresponding values, and sum them. The formula is a dot product, repeated for every output position.

The inner dimensions must match. For example:

| Matrix | Shape | Role |
| --- | --- | --- |
| $A$ | $[128,768]$ | 128 input rows of width 768 |
| $B$ | $[768,768]$ | Learned weights |
| $C$ | $[128,768]$ | 128 output rows of width 768 |

Every output element in this example is a dot product of length 768. This is the shape logic behind a Transformer projection $Q=XW_Q$: the input representation $X$ is multiplied by a learned weight matrix $W_Q$.

The notebook starts with this CPU reference:

```python
def matmul_reference(A, B):
    m, k = len(A), len(A[0])
    assert len(B) == k and all(len(row) == len(B[0]) for row in B)
    n = len(B[0])
    return [[sum(A[i][p] * B[p][j] for p in range(k)) for j in range(n)] for i in range(m)]
```

![A row of A and a column of B produce one output value](assets/module-26/dot-product-and-layout.svg)

*Figure 1. A single output is a dot product. Pause and compute $C_{1,0}$ before following the highlighted row and column.*

For the lab we use square, row-major FP32 matrices of shape $[N,N]$. Their data is stored in flat arrays: element $(row,col)$ is at `row * N + col`. In a $4\times4$ matrix, $(1,2)$ sits at offset $1\times4+2=6$.

| Row | Column 0 | Column 1 | Column 2 | Column 3 |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0 | 1 | 2 | 3 |
| 1 | 4 | 5 | **6** | 7 |
| 2 | 8 | 9 | 10 | 11 |
| 3 | 12 | 13 | 14 | 15 |

Thus `A[row * N + k]` reads position $(row,k)$, and `B[k * N + col]` reads $(k,col)$. The two-dimensional CUDA launch gives each thread its output `row` and `col`.

If $C$ is $4\times4$, there are 16 outputs. The following table makes the one-thread-per-output assignment explicit:

| Output row | Thread output assignments |
| --- | --- |
| First output row | $C[0,0], C[0,1], C[0,2], C[0,3]$ |
| Second output row | $C[1,0], C[1,1], C[1,2], C[1,3]$ |
| Third output row | $C[2,0], C[2,1], C[2,2], C[2,3]$ |
| Fourth output row | $C[3,0], C[3,1], C[3,2], C[3,3]$ |

The rows in this table organize the explanation; an actual CUDA launch may use a different block shape. The kernel below uses `blockIdx`, `blockDim`, and `threadIdx` so it works with a two-dimensional grid.

The naive kernel assigns one thread to one output:

```cpp
__global__ void matmul_naive(const float* A, const float* B, float* C, int N) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; ++k) {
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}
```

Neighboring output columns need the same row of A. Threads computing $C[0,0]$, $C[0,1]$, and $C[0,2]$ all need $A[0,0]$, $A[0,1]$, and so on. Each thread issues those loads independently. Caches can satisfy some requests, but this kernel does not explicitly arrange reuse. It also reads different columns of B as its loop advances. Tiling will organize cooperation among threads in a block.

## 2. Reuse input tiles in shared memory

Divide C into $T\times T$ output tiles. One CUDA block owns each output tile. It walks along the inner dimension in chunks of $T$, loading one tile from A and one from B per step. The threads reuse those values from block-local shared memory.

For a $4\times4$ example and $T=2$, the top-left output tile is

$$C_{00}=A_{00}B_{00}+A_{01}B_{10},$$

where each symbol is a $2\times2$ matrix tile. These are matrix products and a matrix sum, rather than scalar operations.

![Two pairs of input tiles accumulate into one output tile](assets/module-26/tile-accumulation.svg)

*Figure 2. Read the top row as the first contribution and the bottom row as the second. Pause and predict what changes if the inner dimension needs a third tile.*

### Choose an output tile

Pause and name the two input-tile pairs needed for each output tile of a $4\times4$ product with $2\times2$ tiles. The first subscript of an A tile chooses output rows; the second chooses an inner-dimension chunk. The first subscript of a B tile chooses that inner chunk; the second chooses output columns.

<details>
<summary>Reveal all four tile equations</summary>

| Output tile | First inner chunk | Second inner chunk |
| --- | --- | --- |
| Top left $C_{00}$ | $A_{00}B_{00}$ | $A_{01}B_{10}$ |
| Top right $C_{01}$ | $A_{00}B_{01}$ | $A_{01}B_{11}$ |
| Bottom left $C_{10}$ | $A_{10}B_{00}$ | $A_{11}B_{10}$ |
| Bottom right $C_{11}$ | $A_{10}B_{01}$ | $A_{11}B_{11}$ |

Each row of this table means “add the two listed matrix products.”

</details>

Use this concrete top-left tile to see the accumulation:

$$
A_{00}=\begin{bmatrix}1&2\\5&6\end{bmatrix},\quad
A_{01}=\begin{bmatrix}3&4\\7&8\end{bmatrix},\quad
B_{00}=\begin{bmatrix}1&0\\0&1\end{bmatrix},\quad
B_{10}=\begin{bmatrix}3&0\\0&3\end{bmatrix}.
$$

The first contribution is $A_{00}$; the second is $3A_{01}$. Together they give $C_{00}=\begin{bmatrix}10&14\\26&30\end{bmatrix}$. The notebook checks this arithmetic on the CPU.

<details>
<summary>Reveal the two accumulation steps</summary>

After the first tile pair, the running output tile is $\begin{bmatrix}1&2\\5&6\end{bmatrix}$. After the second pair, add $\begin{bmatrix}9&12\\21&24\end{bmatrix}$ to get $\begin{bmatrix}10&14\\26&30\end{bmatrix}$. A third inner-dimension tile would add a third partial matrix to the same running result.

</details>

### Where the data lives

| Location | What this kernel stores there | Why |
| --- | --- | --- |
| GPU global memory | Full A, B, and C matrices | Large capacity, accessible by all blocks. |
| Shared memory | One A tile and one B tile per block | Fast reuse by threads of that block. |
| Thread registers | Each thread's running `sum` | Fast access for repeated accumulation. |

The block cooperatively moves input values from global memory into shared memory. It then performs several multiply-add steps using those staged values. The formula for $C$ is unchanged; the optimization is data reuse.

With $T=16$, one block has $16\times16=256$ threads. Each thread loads one A value and one B value per inner-dimension tile, then computes one C value. It keeps its running `sum` in a register.

```cpp
constexpr int TILE = 16;

__global__ void matmul_tiled(const float* A, const float* B, float* C, int N) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row = blockIdx.y * TILE + ty;
    const int col = blockIdx.x * TILE + tx;
    float sum = 0.0f;

    for (int tile = 0; tile < (N + TILE - 1) / TILE; ++tile) {
        const int a_col = tile * TILE + tx;
        const int b_row = tile * TILE + ty;
        As[ty][tx] = (row < N && a_col < N) ? A[row * N + a_col] : 0.0f;
        Bs[ty][tx] = (b_row < N && col < N) ? B[b_row * N + col] : 0.0f;
        __syncthreads();
        for (int k = 0; k < TILE; ++k) {
            sum += As[ty][k] * Bs[k][tx];
        }
        __syncthreads();
    }
    if (row < N && col < N) {
        C[row * N + col] = sum;
    }
}
```

The first barrier waits for every thread to finish loading before any thread reads the shared tiles. The second waits for every thread to finish using those tiles before the next iteration overwrites them. Both barriers sit outside the boundary condition, so all threads in a block reach them.

### Walk through one tile iteration

1. **Assign an output:** `row = blockIdx.y * TILE + ty` and `col = blockIdx.x * TILE + tx` locate this thread's $C[row,col]$.
2. **Pick the current input positions:** `a_col = tile * TILE + tx` and `b_row = tile * TILE + ty` select one A and one B value for cooperative loading.
3. **Load or zero-fill:** every thread writes one slot in `As` and one in `Bs`. A block of 256 threads fills 256 values in each shared tile.
4. **Synchronize:** the first `__syncthreads()` ensures those writes are visible to every thread in the block.
5. **Multiply and accumulate:** each thread loops over $k=0,\ldots,TILE-1$, reading shared values and updating its register `sum`.
6. **Synchronize again:** the second barrier prevents the next tile's loads from overwriting values another thread still needs.

For $N=512$ and `TILE=16`, each output tile needs $512/16=32$ such iterations along the inner dimension.

![Load, synchronize, compute, synchronize, then advance to the next tile](assets/module-26/tile-barriers.svg)

*Figure 3. Two barriers protect different phases. Pause and identify which data race each barrier prevents.*

When $N=37$, the grid is $3\times3$ blocks, because $\lceil37/16\rceil=3$ in each output dimension. The last row, column, and inner-dimension tiles are partial. Eleven positions along each edge lie outside the matrix. Invalid loads contribute zero, and only valid output coordinates are written. These checks preserve safe access while every thread still participates in the barriers. Putting either barrier inside `if (row < N && col < N)` could leave some threads waiting for block peers that never reach it.

For one $16\times16$ output tile and one inner-dimension tile, naive threads issue $256\times16\times2=8{,}192$ operand load instructions. The tiled block issues $256+256=512$ cooperative global loads for that contribution, an idealized 16-fold reduction in load requests:

$$\frac{8{,}192}{512}=16.$$

This is a count of logical global-load instructions for that tile contribution. Cache hits, synchronization, instruction cost, and memory behavior mean it is **not** a promise of 16-fold speedup.

## 3. Compile, verify, and measure

The complete program is [matmul.cu](../notebooks/module26/matmul.cu). It contains both kernels, a CPU reference check for the non-aligned $N=37$ case, and CUDA-event timing for $N\in\{37,256,512,1024\}$.

The complete source is included here so you can study the host code alongside both kernels. The file in `notebooks/module26/` contains the same program.

```cpp
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <initializer_list>
#include <iostream>
#include <vector>

#define CUDA_CHECK(call)                                                   \
    do {                                                                   \
        cudaError_t error = (call);                                        \
        if (error != cudaSuccess) {                                        \
            std::cerr << "CUDA error at line " << __LINE__ << ": "         \
                      << cudaGetErrorString(error) << '\n';               \
            std::exit(EXIT_FAILURE);                                      \
        }                                                                  \
    } while (0)

constexpr int TILE = 16;

__global__ void matmul_naive(const float* A, const float* B, float* C, int N) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; ++k) {
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

__global__ void matmul_tiled(const float* A, const float* B, float* C, int N) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row = blockIdx.y * TILE + ty;
    const int col = blockIdx.x * TILE + tx;
    float sum = 0.0f;

    for (int tile = 0; tile < (N + TILE - 1) / TILE; ++tile) {
        const int a_col = tile * TILE + tx;
        const int b_row = tile * TILE + ty;
        As[ty][tx] = (row < N && a_col < N) ? A[row * N + a_col] : 0.0f;
        Bs[ty][tx] = (b_row < N && col < N) ? B[b_row * N + col] : 0.0f;
        __syncthreads();
        for (int k = 0; k < TILE; ++k) {
            sum += As[ty][k] * Bs[k][tx];
        }
        __syncthreads();
    }
    if (row < N && col < N) {
        C[row * N + col] = sum;
    }
}

void launch(bool tiled, const float* A, const float* B, float* C, int N) {
    const dim3 threads(TILE, TILE);
    const dim3 blocks((N + TILE - 1) / TILE, (N + TILE - 1) / TILE);
    if (tiled) {
        matmul_tiled<<<blocks, threads>>>(A, B, C, N);
    } else {
        matmul_naive<<<blocks, threads>>>(A, B, C, N);
    }
}

float benchmark(bool tiled, const float* A, const float* B, float* C, int N) {
    for (int i = 0; i < 5; ++i) {
        launch(tiled, A, B, C, N);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    constexpr int repeats = 20;
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < repeats; ++i) {
        launch(tiled, A, B, C, N);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float total_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return total_ms / repeats;
}

void verify(bool tiled, const float* A, const float* B, float* C,
            const std::vector<float>& h_A, const std::vector<float>& h_B, int N) {
    const size_t elements = size_t(N) * N;
    const size_t bytes = elements * sizeof(float);
    std::vector<float> h_C(elements);
    launch(tiled, A, B, C, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_C.data(), C, bytes, cudaMemcpyDeviceToHost));
    float max_error = 0.0f;
    for (int row = 0; row < N; ++row) {
        for (int col = 0; col < N; ++col) {
            float reference = 0.0f;
            for (int k = 0; k < N; ++k) {
                reference += h_A[row * N + k] * h_B[k * N + col];
            }
            max_error = std::max(max_error,
                std::fabs(reference - h_C[row * N + col]));
        }
    }
    std::cout << (tiled ? "Tiled" : "Naive")
              << " max error: " << max_error << '\n';
    if (max_error > 1e-3f) {
        std::exit(EXIT_FAILURE);
    }
}

void run(int N) {
    const size_t elements = size_t(N) * N;
    const size_t bytes = elements * sizeof(float);
    std::vector<float> h_A(elements), h_B(elements);
    for (size_t i = 0; i < elements; ++i) {
        h_A[i] = float(int(i % 17) - 8) / 17.0f;
        h_B[i] = float(int(i % 13) - 6) / 13.0f;
    }
    float *A = nullptr, *B = nullptr, *C = nullptr;
    CUDA_CHECK(cudaMalloc(&A, bytes));
    CUDA_CHECK(cudaMalloc(&B, bytes));
    CUDA_CHECK(cudaMalloc(&C, bytes));
    CUDA_CHECK(cudaMemcpy(A, h_A.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(B, h_B.data(), bytes, cudaMemcpyHostToDevice));

    if (N == 37) {
        verify(false, A, B, C, h_A, h_B, N);
        verify(true, A, B, C, h_A, h_B, N);
    }
    const float naive_ms = benchmark(false, A, B, C, N);
    const float tiled_ms = benchmark(true, A, B, C, N);
    const double flops = 2.0 * double(N) * N * N;
    std::cout << "N = " << N << '\n';
    std::cout << "Naive: " << naive_ms << " ms, "
              << flops / (naive_ms / 1000.0) / 1e9 << " GFLOP/s\n";
    std::cout << "Tiled: " << tiled_ms << " ms, "
              << flops / (tiled_ms / 1000.0) / 1e9 << " GFLOP/s\n";
    std::cout << "Speedup: " << naive_ms / tiled_ms << "x\n\n";
    CUDA_CHECK(cudaFree(A));
    CUDA_CHECK(cudaFree(B));
    CUDA_CHECK(cudaFree(C));
}

int main() {
    for (int N : {37, 256, 512, 1024}) {
        run(N);
    }
    return EXIT_SUCCESS;
}
```

### Check the CUDA environment

Run both commands in the Lightning AI terminal or another CUDA development environment. `nvidia-smi` tells you whether the driver can see the GPU; `nvcc` checks for the CUDA Toolkit compiler. PyTorch can use a GPU even if the shell has no `nvcc`.

```bash
nvidia-smi
nvcc --version
```

### Compile and run

From the repository root on an NVIDIA T4:

```bash
nvcc -O3 -arch=sm_75 notebooks/module26/matmul.cu -o /tmp/module26-matmul
/tmp/module26-matmul
```

Use a matching architecture flag for other GPUs. The program reports maximum absolute error for each kernel at $N=37$, then per-kernel milliseconds, GFLOP/s, and the naive-to-tiled time ratio. The measurements exclude allocation and host-device transfers. They include repeated launches on the default stream after warm-up.

Its output has this structure; the numbers must come from your own run:

```text
Naive max error: ...
Tiled max error: ...
N = 37
Naive: ... ms, ... GFLOP/s
Tiled: ... ms, ... GFLOP/s
Speedup: ...x

N = 256
...
N = 512
...
N = 1024
...
```

The $N=37$ case is deliberately not divisible by 16. If we checked only $N=512$, a bug in the partial-tile guards might be hidden. For this small case, the program compares **both** GPU kernels against a CPU reference and exits with failure if either maximum absolute error exceeds $10^{-3}$. It times the small case too, though larger cases are more useful for throughput comparisons.

### Read the timing code

The program launches each kernel five times for warm-up, synchronizes, then records CUDA events around 20 more launches. It synchronizes on the stop event before reading elapsed time. Dividing event time by 20 gives mean time per launch. This is GPU kernel timing; it does not include allocating arrays, filling host inputs, or copying them to the device. For very short kernels, repeated-launch and event overhead still affect the interpretation.

The standard GEMM work estimate counts one multiplication and one addition per inner step:

$$\text{FLOPs}\approx2MNK,\qquad\text{square case}\approx2N^3.$$

For $N=1024$, the work estimate is

$$2\times1024^3=2{,}147{,}483{,}648\text{ operations}.$$

A **hypothetical** 10 ms time would imply

$$\frac{2.147\times10^9}{0.010}\approx214.7\text{ GFLOP/s}.$$

This convention counts a multiply and an add as two floating-point operations. Actual results depend on GPU, clocks, compiler, and competing work. Small matrices may be dominated by launch and synchronization overhead. GFLOP/s helps compare kernels on the same mathematical workload, but does not by itself tell you how close a kernel is to optimal.

| Change | Observation | Lesson |
| --- | --- | --- |
| Run $N=37$ | Both max errors stay below the tolerance | Edge tiles and barriers preserve correctness. |
| Increase $N$ from 256 to 1024 | Compare latency, GFLOP/s, and speedup | The benefit of reuse depends on problem size. |
| Change `TILE` to 8 or 32 | Recompile, verify, and benchmark | Tile size changes threads, shared memory, and occupancy. |

For the tile-size experiment, a $32\times32$ block has 1,024 threads, the common architectural maximum for a CUDA block. Whether that configuration runs well is a separate measurement. The notebook leaves benchmark outputs empty until you run it.

### Why production GEMM can still be much faster

| Optimization | Educational tiled kernel | Production GEMM |
| --- | --- | --- |
| Shared-memory tiling | Yes, one 16×16 pair at a time | Often uses larger or carefully shaped tiles. |
| Outputs per thread | One | Often several, increasing register reuse. |
| Register-level reuse | One running accumulator | More extensive register tiling. |
| Tensor Cores | No | Often for supported data types and shapes. |
| Memory access | Basic row-major indexing | Tuned layouts and vectorized, coalesced loads. |
| Load/compute overlap | No pipeline | Often pipelines future tile loads with computation. |
| Specialization | One square FP32 path | Multiple kernels for architectures, shapes, and dtypes. |

Our T4 target supports Tensor Cores, but neither educational kernel uses them. Comparing their FP32 results directly with a Tensor Core path can obscure the algorithmic lesson. A library such as cuBLAS is a useful performance reference once data type, shape, warm-up, and timing method are aligned. The tiled kernel may improve over the naive kernel without approaching cuBLAS throughput.

## 4. Connect GEMM to inference

For a linear layer, $Y=XW$ with a hidden width of 4,096:

| Inference situation | $X$ | $W$ | $Y$ | Reuse opportunity |
| --- | --- | --- | --- | --- |
| Prefill of 512 tokens | $[512,4096]$ | $[4096,4096]$ | $[512,4096]$ | Weight values serve many token rows. |
| Decode one request | $[1,4096]$ | $[4096,4096]$ | $[1,4096]$ | Closer to matrix-vector multiplication. |
| Decode 32 batched requests | $[32,4096]$ | $[4096,4096]$ | $[32,4096]$ | More rows can reuse the same weights. |

Prefill presents many output elements and opportunities for reuse. Single-request decode has a different balance of parallel work and memory traffic. Batching decode requests can turn many separate matrix-vector-like operations into a larger matrix multiplication. The inference scheduler determines how many token rows are processed together; the GEMM implementation determines how efficiently the GPU processes them.

### Practical experiments

1. **Change matrix size:** compare 256, 512, 1,024, and optionally 2,048. Record naive and tiled latency, GFLOP/s, and speedup. Does the tiled advantage change with size?
2. **Change tile size:** set `TILE` to 8, 16, and 32. Rebuild each version and rerun the $N=37$ correctness check before comparing speed. The block contains $TILE^2$ threads, and two shared arrays consume $2\times TILE^2\times4$ bytes.
3. **Compare with PyTorch or cuBLAS:** use matching FP32 shapes, warm up each path, and use GPU event timing. Record whether the library uses a different arithmetic path or settings.

Use the pattern **change → observation → lesson**: change one setting, record what happened, then explain the likely role of data reuse, occupancy, cache behavior, or overhead. A surprising result is useful if you can connect it to a plausible mechanism and repeat it.

## Knowledge check

1. In naive GEMM, what does each thread compute: a complete matrix, one output element, or an entire block?
2. Why load A and B tiles into shared memory: to change the numerical result, to reuse data, or because registers cannot store numbers?
3. Why is the first `__syncthreads()` necessary: to wait for tile loads, to copy data from the CPU, or to allocate another grid?
4. Why is the second `__syncthreads()` necessary before the next tile iteration?
5. Why does the tiled kernel write zeros for invalid input positions?
6. Why can cuBLAS outperform this tiled kernel?
7. Why does a batched decode projection offer more weight reuse than one request alone?

<details>
<summary>Answers</summary>

1. One output element, a dot product of an A row and a B column.
2. To reuse data and reduce redundant global-memory load requests.
3. To wait until all threads have loaded their shared tile values.
4. It prevents overwriting shared values while another thread still uses them.
5. Zero padding makes partial tiles safe and gives no contribution from out-of-range positions.
6. It uses more optimization, which can include register tiling, tuned memory layouts, pipelining, and Tensor Cores for supported types.
7. More token rows use the same weight matrix in one multiplication.

</details>

## Recap

- **Naive GEMM:** one thread computes one output element and issues loads across the inner dimension.
- **Tiled GEMM:** one block computes an output tile, cooperatively loads input tiles, and reuses them.
- **Two barriers:** one protects readers from incomplete loads; the other protects readers from the next overwrite.
- **Registers:** each thread usually retains its running output sum there.
- **Boundary guards:** zero-fill invalid input slots and skip invalid output stores while keeping all threads at the barriers.
- **Measurement:** verify correctness first, then compare time and GFLOP/s for the same shapes and arithmetic path.
- **Production GEMM:** extends tiling with register reuse, tuned layouts, pipelining, and possibly Tensor Cores.

$$\boxed{\text{Efficient GEMM}=\text{parallel work}+\text{data reuse}+\text{efficient memory access}}.$$

Further reading: [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/), [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/), and [CUTLASS overview](https://developer.nvidia.com/blog/cutlass-linear-algebra-cuda/).
