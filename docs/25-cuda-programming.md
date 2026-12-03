# Module 25 — CUDA Programming: Write Your First GPU Kernel

A CUDA kernel is one function executed by many GPU threads. Vector addition makes the assignment of data to threads visible. We will follow a program through memory allocation, launch, validation, and measurement, then connect those choices to inference kernels.

**Central idea:** each thread computes its own index, checks whether that index is valid, and works on the corresponding data. A kernel launch submits many such threads; the GPU schedules them over time.

## 1. Give each thread an element

For two arrays, vector addition means $C[i] = A[i] + B[i]$ for each valid $i$. A CPU version is:

```python
A = [1, 2, 3, 4, 5, 6, 7, 8]
B = [10, 20, 30, 40, 50, 60, 70, 80]
C = [a + b for a, b in zip(A, B)]
assert C == [11, 22, 33, 44, 55, 66, 77, 88]
```

In CUDA, a different logical thread handles each element. The GPU groups threads into **blocks**; all blocks in one launch form a **grid**. A **warp** is a hardware scheduling group of 32 threads on NVIDIA GPUs. A **streaming multiprocessor (SM)** executes blocks and warps; a block is not an SM.

![Three blocks of four threads and their global indices](assets/module-25/grid-indexing.svg)

*Figure 1. With four threads per block, block 2 contains global indices 8–11. Pause and predict the index for thread 1 in block 2 before reading on.*

For a one-dimensional launch, the index is

$$i = \texttt{blockIdx.x} \times \texttt{blockDim.x} + \texttt{threadIdx.x}.$$

Thus block 2, thread 1 has $i=2\times4+1=9$. These names are CUDA built-ins: `blockIdx.x` identifies the block, `blockDim.x` gives threads per block, and `threadIdx.x` identifies a thread within its block.

```cpp
__global__ void vector_add(const float* A, const float* B, float* C, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        C[i] = A[i] + B[i];
    }
}
```

`__global__` declares a device kernel launched by host code. Every launched thread executes this function, but with its own built-in indices. The guard prevents out-of-bounds access when the launch contains more threads than elements.

For $N=10$ and four threads per block, ceiling division gives $\lceil10/4\rceil=3$ blocks, hence 12 thread instances. Indices 0–9 add elements; 10 and 11 skip the body.

![Ten valid indices and two inactive boundary threads](assets/module-25/boundary-guard.svg)

*Figure 2. The final block is partly unused. Removing the guard could read or write beyond an allocation.*

<details>
<summary>Check the launch geometry</summary>

For 1,000 elements and 256 threads per block, $\lceil1000/256\rceil=4$ blocks launch 1,024 threads. The last 24 skip the array access. The same calculation is available in the companion notebook.

</details>

## 2. Run the complete program

The runnable CUDA C++ source is [vector_add.cu](../notebooks/module25/vector_add.cu). CUDA uses the `.cu` extension for code compiled by `nvcc`. The host part initializes arrays, allocates device memory, copies inputs, launches the kernel, copies the result back, verifies it, and frees device memory.

Check the environment:

```bash
nvidia-smi
nvcc --version
```

`nvidia-smi` checks driver and GPU visibility; `nvcc` checks the CUDA compiler. A T4 has compute capability 7.5, so `sm_75` is suitable **for that GPU**. On a different GPU, select its supported target architecture.

From the repository root, compile and run:

```bash
nvcc -O3 -arch=sm_75 notebooks/module25/vector_add.cu -o /tmp/module25-vector-add
/tmp/module25-vector-add
```

The key host-side sequence is:

```cpp
CUDA_CHECK(cudaMalloc(&d_A, bytes));
CUDA_CHECK(cudaMalloc(&d_B, bytes));
CUDA_CHECK(cudaMalloc(&d_C, bytes));
CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytes, cudaMemcpyHostToDevice));
CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytes, cudaMemcpyHostToDevice));

const int num_blocks = (N + threads_per_block - 1) / threads_per_block;
vector_add<<<num_blocks, threads_per_block>>>(d_A, d_B, d_C, N);
CUDA_CHECK(cudaGetLastError());
CUDA_CHECK(cudaDeviceSynchronize());
CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, bytes, cudaMemcpyDeviceToHost));
```

The triple angle brackets specify the launch grid and block dimensions. `cudaGetLastError()` catches launch errors; `cudaDeviceSynchronize()` waits and reports asynchronous execution errors. A normal launch can return control to the CPU before the kernel finishes. The program prints `C[0] = 0` through `C[9] = 99`, then `Correct: YES` if verification succeeds.

![Host to device copies, kernel launch, synchronization, and result copy](assets/module-25/host-device-flow.svg)

*Figure 3. Follow the arrows from host input arrays to device arrays and back. Which operation would you omit if the next GPU kernel consumed `d_C` directly?*

| Operation | Role |
| --- | --- |
| `cudaMalloc` | Allocate device memory. |
| `cudaMemcpy` | Copy between host and device memory. |
| `kernel<<<blocks, threads>>>` | Submit device work. |
| `cudaGetLastError` | Check launch errors. |
| `cudaDeviceSynchronize` | Wait for prior device work and surface execution errors. |
| `cudaFree` | Release device memory. |

The explicit synchronization helps in this first exercise. In a pipeline, synchronize where a host dependency or measurement requires it; unnecessary waits limit overlap.

## 3. Reason about block size and bandwidth

Four threads per block make indexing easy to inspect, but a warp has 32 lanes. A four-thread block uses only four of those lanes for useful work. Practical candidates such as 64, 128, 256, and 512 threads per block deserve measurement. Register use, shared memory, occupancy, and workload shape all influence the result; there is no universal best size.

The notebook computes launch geometry for different sizes. For example, $N=1{,}000{,}000$ and 256 threads per block yields 3,907 blocks, 1,000,192 launched threads, and 192 boundary threads. This says how much work was submitted, **not** how many threads execute simultaneously.

Each FP32 element involves roughly two four-byte reads and one four-byte write for one addition. Ignoring caches and ancillary traffic, arithmetic intensity is

$$\mathrm{AI} \approx \frac{1\ \mathrm{FLOP}}{12\ \mathrm{bytes}} \approx 0.083\ \mathrm{FLOP/byte}.$$

For a sufficiently large array, device memory bandwidth often dominates. For small arrays, launch overhead can dominate instead. Repeated runs may hit caches, so calculated effective bandwidth need not equal physical DRAM bandwidth.

## 4. Measure the kernel

The second source file, [benchmark.cu](../notebooks/module25/benchmark.cu), uses $N=2^{22}=4{,}194{,}304$ FP32 elements. Each of its three arrays uses 16 MiB. The benchmark initializes inputs on the GPU, warms up each block-size configuration, then measures 100 launches with CUDA events. It excludes host transfers and allocation from the timed interval.

```bash
nvcc -O3 -arch=sm_75 notebooks/module25/benchmark.cu -o /tmp/module25-benchmark
/tmp/module25-benchmark
```

Its measurement logic is:

```cpp
CUDA_CHECK(cudaEventRecord(start));
for (int i = 0; i < repeats; ++i) {
    vector_add<<<blocks, threads>>>(A, B, C, N);
}
CUDA_CHECK(cudaGetLastError());
CUDA_CHECK(cudaEventRecord(stop));
CUDA_CHECK(cudaEventSynchronize(stop));
CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
```

CUDA events measure elapsed time on the GPU stream. Dividing by `repeats` gives mean time per launch **for this repeated workload**. Estimated effective bandwidth is $3N\times4\text{ bytes}/t$. For a hypothetical $t=0.30$ ms, this is $50{,}331{,}648/0.0003\approx167.8$ GB/s. That is an example calculation, not an expected T4 result.

| Change | Observation to record | Lesson to test |
| --- | --- | --- |
| Block size: 64, 128, 256, 512 | Kernel time and effective GB/s | More threads per block need not be faster. |
| $N$: $2^{16}$, $2^{20}$, $2^{24}$ | Whether the winning size changes | Workload size changes overhead and memory traffic. |
| GPU load | Variation between runs | Timing depends on system conditions. |

Do not interpret a single timing as a hardware peak. The zero-filled inputs make the timed kernel easy to isolate, but this benchmark does not verify output values; the small first program handles correctness.

## 5. Connect the kernel to inference

A Transformer inference step invokes many GPU operations. A residual addition, $Y=X+\operatorname{Attention}(X)$, has the same elementwise pattern as vector addition. RMSNorm, RoPE, attention, sampling, and KV-cache movement require richer indexing, reductions, or memory access, but still assign data and work to device threads. Depending on the operation, vLLM may use CUDA kernels, Triton kernels, or GPU libraries.

Fusion can combine an elementwise operation with a neighboring operation so an intermediate tensor avoids a separate global-memory write and read. PagedAttention adds an indirection through physical KV blocks: finding the right address becomes part of the kernel's work. The basic checklist remains: identify each thread's work, locate the data, guard boundaries, and measure the actual cost.

## Knowledge check

1. What global index does block 3, thread 10 have with 256 threads per block?
2. How many blocks and inactive boundary threads does $N=1{,}000$ require at 256 threads per block?
3. Why does the small program synchronize before checking the returned results?
4. Why can repeated effective bandwidth differ from DRAM bandwidth?

<details>
<summary>Answers</summary>

1. $3\times256+10=778$.
2. Four blocks; 24 boundary threads.
3. It waits for device work to complete and surfaces execution errors before host verification.
4. Repeated launches can reuse data from caches; the estimate counts logical array bytes, not measured DRAM transactions.

</details>

**Mental model:** a launch creates a grid of logical workers. Each worker maps its coordinates to an element, checks its bounds, performs device-memory work, and finishes. The host controls data movement and launch; events and synchronization make completion observable.

Further reading: [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/) and [CUDA C++ introductory example](https://developer.nvidia.com/blog/even-easier-introduction-cuda/).
