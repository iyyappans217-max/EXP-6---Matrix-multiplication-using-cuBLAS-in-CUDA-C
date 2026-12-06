# EXP-6---Matrix-multiplication-using-cuBLAS-in-CUDA-C
## Register Number: 212225230108
## Name: Iyyappan S
## Date: 01/12/2026

# Objective
To implement matrix multiplication on the GPU using the cuBLAS library in CUDA C, and analyze the performance improvement over CPU-based matrix multiplication by leveraging GPU acceleration.

# AIM:
To utilize the cuBLAS library for performing matrix multiplication on NVIDIA GPUs, enhancing the performance of matrix operations by parallelizing computations and utilizing efficient GPU memory access.

Code Overview
In this experiment, you will work with the provided CUDA C code that performs matrix multiplication using the cuBLAS library. The code initializes two matrices (A and B) on the host, transfers them to the GPU device, and uses cuBLAS functions to compute the matrix product (C). The resulting matrix C is then transferred back to the host for verification and output.

# EQUIPMENTS REQUIRED:
Hardware:
PC with NVIDIA GPU
Google Colab with NVCC compiler
Software:
CUDA Toolkit (with cuBLAS library)
NVCC (NVIDIA CUDA Compiler)
Sample datasets for matrix multiplication (e.g., random matrices)

# PROCEDURE:
Tasks:
Initialize Host Memory:

Allocate memory for matrices A, B, and C on the host (CPU). Use random values for matrices A and B.
Allocate Device Memory:

Allocate corresponding memory on the GPU device for matrices A, B, and C using cudaMalloc().
Transfer the host matrices A and B to the GPU device using cudaMemcpy().
Matrix Multiplication using cuBLAS:

Initialize the cuBLAS library using cublasCreate().
Use the cublasSgemm() function to perform single-precision matrix multiplication on the GPU. This function computes the matrix product C = alpha * A * B + beta * C.
Retrieve and Print Results:

Copy the resulting matrix C from the device back to the host memory using cudaMemcpy().
Print the matrices A, B, and C to verify the correctness of the multiplication.
Clean Up Resources:

Free the allocated host and device memory using free() and cudaFree().
Shutdown the cuBLAS library using cublasDestroy().

Performance Analysis:
Measure the execution time of matrix multiplication using the cuBLAS library with different matrix sizes (e.g., 256x256, 512x512, 1024x1024).
Experiment with varying block sizes (e.g., 16, 32, 64 threads per block) and analyze their effect on execution time.
Compare the performance of the GPU-based matrix multiplication using cuBLAS with a standard CPU-based matrix multiplication implementation.
# PROGRAM:

Matrix Multiplication.cu
```
%%writefile matrix_multiplication.cu

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#define N 2

int main()
{
    float A[N * N] = {1, 2, 3, 4};
    float B[N * N] = {5, 6, 7, 8};
    float C[N * N] = {0, 0, 0, 0};

    float *d_A, *d_B, *d_C;

    const float alpha = 1.0f;
    const float beta = 0.0f;

    // Allocate GPU memory
    cudaMalloc((void**)&d_A, N * N * sizeof(float));
    cudaMalloc((void**)&d_B, N * N * sizeof(float));
    cudaMalloc((void**)&d_C, N * N * sizeof(float));

    // Copy matrices from CPU to GPU
    cudaMemcpy(d_A, A, N * N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B, N * N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_C, C, N * N * sizeof(float), cudaMemcpyHostToDevice);

    // Initialize cuBLAS
    cublasHandle_t handle;
    cublasCreate(&handle);

    // Perform matrix multiplication
    cublasSgemm(handle,
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                N, N, N,
                &alpha,
                d_B, N,
                d_A, N,
                &beta,
                d_C, N);

    // Copy result from GPU to CPU
    cudaMemcpy(C, d_C, N * N * sizeof(float), cudaMemcpyDeviceToHost);

    // Display Matrix A
    printf("Matrix A:\n");
    for(int i = 0; i < N; i++)
    {
        for(int j = 0; j < N; j++)
            printf("%.1f ", A[i * N + j]);
        printf("\n");
    }

    // Display Matrix B
    printf("\nMatrix B:\n");
    for(int i = 0; i < N; i++)
    {
        for(int j = 0; j < N; j++)
            printf("%.1f ", B[i * N + j]);
        printf("\n");
    }

    // Display Result Matrix C
    printf("\nResult Matrix C:\n");
    for(int i = 0; i < N; i++)
    {
        for(int j = 0; j < N; j++)
            printf("%.1f ", C[i * N + j]);
        printf("\n");
    }

    printf("\nMatrix Multiplication Completed Successfully!\n");

    // Release resources
    cublasDestroy(handle);

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return 0;
}
```


```
%%writefile performance.cu

#include <stdio.h>
#include <stdlib.h>
#include <chrono>
#include <cuda_runtime.h>
#include <cublas_v2.h>

void cpuMatrixMultiply(float *A, float *B, float *C, int N)
{
    for(int i = 0; i < N; i++)
    {
        for(int j = 0; j < N; j++)
        {
            C[i*N+j] = 0;

            for(int k = 0; k < N; k++)
            {
                C[i*N+j] += A[i*N+k] * B[k*N+j];
            }
        }
    }
}

void testPerformance(int N)
{
    float *A, *B, *C;
    float *d_A, *d_B, *d_C;

    A = (float*)malloc(N*N*sizeof(float));
    B = (float*)malloc(N*N*sizeof(float));
    C = (float*)malloc(N*N*sizeof(float));

    for(int i = 0; i < N*N; i++)
    {
        A[i] = 1.0f;
        B[i] = 2.0f;
    }

    cudaMalloc(&d_A, N*N*sizeof(float));
    cudaMalloc(&d_B, N*N*sizeof(float));
    cudaMalloc(&d_C, N*N*sizeof(float));

    cudaMemcpy(d_A, A, N*N*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B, N*N*sizeof(float), cudaMemcpyHostToDevice);

    cublasHandle_t handle;
    cublasCreate(&handle);

    float alpha = 1.0f;
    float beta = 0.0f;

    // CPU execution time
    auto cpuStart = std::chrono::high_resolution_clock::now();

    cpuMatrixMultiply(A, B, C, N);

    auto cpuEnd = std::chrono::high_resolution_clock::now();

    float cpuTime =
        std::chrono::duration<float, std::milli>(cpuEnd - cpuStart).count();

    // GPU execution time
    cudaEvent_t start, stop;

    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    cublasSgemm(handle,
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                N, N, N,
                &alpha,
                d_B, N,
                d_A, N,
                &beta,
                d_C, N);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float gpuTime;
    cudaEventElapsedTime(&gpuTime, start, stop);

    printf("\nMatrix Size: %d x %d\n", N, N);
    printf("CPU Execution Time: %.4f ms\n", cpuTime);
    printf("GPU Execution Time: %.4f ms\n", gpuTime);
    printf("Speedup: %.2fx\n", cpuTime / gpuTime);

    cublasDestroy(handle);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    free(A);
    free(B);
    free(C);
}

int main()
{
    printf("CPU vs GPU Matrix Multiplication\n");

    testPerformance(256);
    testPerformance(512);
    testPerformance(1024);
    printf("Program executed Successfully");
    return 0;
}
```
---

# OUTPUT:
```

Matrix A:
1.0 2.0 
3.0 4.0 

Matrix B:
5.0 6.0 
7.0 8.0 

Result Matrix C:
19.0 22.0 
43.0 50.0 

Matrix Multiplication Completed Successfully!
```
---
```
CPU vs GPU Matrix Multiplication

Matrix Size: 256 x 256
CPU Execution Time: 94.2814 ms
GPU Execution Time: 19.6180 ms
Speedup: 4.81x

Matrix Size: 512 x 512
CPU Execution Time: 1258.0490 ms
GPU Execution Time: 0.3141 ms
Speedup: 4005.50x

Matrix Size: 1024 x 1024
CPU Execution Time: 12856.0869 ms
GPU Execution Time: 0.9588 ms
Speedup: 13408.74x
Program executed Successfully
```
# RESULT:

Thus, the matrix multiplication has been successfully implemented using the cuBLAS library in CUDA C, demonstrating the enhanced performance of GPU-based computation over CPU-based approaches.
