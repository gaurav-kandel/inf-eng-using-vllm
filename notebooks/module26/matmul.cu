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
