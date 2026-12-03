#include <cuda_runtime.h>

#include <cstdlib>
#include <initializer_list>
#include <iostream>

#define CUDA_CHECK(call)                                                   \
    do {                                                                   \
        cudaError_t error = (call);                                        \
        if (error != cudaSuccess) {                                        \
            std::cerr << "CUDA error at line " << __LINE__ << ": "         \
                      << cudaGetErrorString(error) << '\n';               \
            std::exit(EXIT_FAILURE);                                      \
        }                                                                  \
    } while (0)

__global__ void vector_add(const float* A, const float* B, float* C, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        C[i] = A[i] + B[i];
    }
}

int main() {
    constexpr int N = 1 << 22;
    constexpr int repeats = 100;
    const size_t bytes = size_t(N) * sizeof(float);
    float *A = nullptr, *B = nullptr, *C = nullptr;
    CUDA_CHECK(cudaMalloc(&A, bytes));
    CUDA_CHECK(cudaMalloc(&B, bytes));
    CUDA_CHECK(cudaMalloc(&C, bytes));
    CUDA_CHECK(cudaMemset(A, 0, bytes));
    CUDA_CHECK(cudaMemset(B, 0, bytes));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    for (int threads : {64, 128, 256, 512}) {
        const int blocks = (N + threads - 1) / threads;
        for (int i = 0; i < 20; ++i) {
            vector_add<<<blocks, threads>>>(A, B, C, N);
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaEventRecord(start));
        for (int i = 0; i < repeats; ++i) {
            vector_add<<<blocks, threads>>>(A, B, C, N);
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float total_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
        const double avg_ms = double(total_ms) / repeats;
        const double effective_gb_s = 3.0 * double(bytes) / (avg_ms / 1000.0) / 1e9;
        std::cout << "Threads/block: " << threads
                  << " | Blocks: " << blocks
                  << " | Kernel ms: " << avg_ms
                  << " | Effective GB/s: " << effective_gb_s << '\n';
    }

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(A));
    CUDA_CHECK(cudaFree(B));
    CUDA_CHECK(cudaFree(C));
    return EXIT_SUCCESS;
}
