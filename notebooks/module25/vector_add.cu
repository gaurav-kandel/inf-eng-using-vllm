#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>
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

__global__ void vector_add(const float* A, const float* B, float* C, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        C[i] = A[i] + B[i];
    }
}

int main() {
    constexpr int N = 10;
    constexpr int threads_per_block = 4;
    const int num_blocks = (N + threads_per_block - 1) / threads_per_block;
    const size_t bytes = size_t(N) * sizeof(float);

    std::vector<float> h_A(N), h_B(N), h_C(N, 0.0f);
    for (int i = 0; i < N; ++i) {
        h_A[i] = static_cast<float>(i);
        h_B[i] = static_cast<float>(10 * i);
    }

    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_B, bytes));
    CUDA_CHECK(cudaMalloc(&d_C, bytes));
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytes, cudaMemcpyHostToDevice));

    vector_add<<<num_blocks, threads_per_block>>>(d_A, d_B, d_C, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, bytes, cudaMemcpyDeviceToHost));

    bool correct = true;
    std::cout << "Blocks: " << num_blocks << '\n';
    std::cout << "Threads per block: " << threads_per_block << '\n';
    for (int i = 0; i < N; ++i) {
        correct &= std::fabs(h_C[i] - (h_A[i] + h_B[i])) <= 1e-5f;
        std::cout << "C[" << i << "] = " << h_C[i] << '\n';
    }
    std::cout << "Correct: " << (correct ? "YES" : "NO") << '\n';

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    return correct ? EXIT_SUCCESS : EXIT_FAILURE;
}
