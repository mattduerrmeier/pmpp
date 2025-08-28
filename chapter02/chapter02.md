---
title: Programming Massively Parallel Processors
date: 2025-08-19
tags: [gpu, gpgpu, cuda, kernels, deep learning]
---

# Chapter 2: Heterogeneous Data Parallel Computing

Data parallelism:
- computation work on independent part of the data
- work can be done in parallel

## 2.1 Data Parallelism

Slow program: usually, because of too much data
- images/videos of trillions of pixels
- molecule fluid of billions of points
- interactions between billions of atoms
- common: data point can be dealt with independently
    - grayscale: applied to each pixel `(r, g, b) -> grey`
    - or small computation that is independent
- reorganize the computation around the data

Grayscale example:
- `(r, g, b) -> grey`
- array of RGB values I -> array of luminance O
- `r, g, b = i[0]; o[0] = weighted_sum(r, g, b)`

Task parallelism: task decomposition of applications
- 2 tasks: vector addition, matrix-vector multiplication
- Task parallelism: the two task can be done independently
- data parallelism is the main source of scalability

## 2.2 CUDA C program structure

CUDA C:
- extends ANSI C (C++) with minimal new syntax and functions
- a host (CPU) and 1...M devices (GPUs)
- CUDA C source can have host + device code
- device code: marked with CUDA C keywords
    - functions or kernels, executed in parallel

Execution:
- start with host serial code
- kernel function call: threads launched on the device
- threads launched by a kernel are called a grid
- grid terminated on completion and the host continues
- simplified model with host and device execution not overlapping

Grid:
- generates many thread, to exploit the data parallelism
- grayscale: each thread a pixel of O
    - num threads by grid launch = number of pixels in the image
- generating and scheduling threads is efficient (not like CPU threads)

Thread:
- simplified view of a processor sequential execution
- code of the program, point in the code of execution, values of variables and ds
- CUDA: parallel execution start with calling kernel
    - runtime launches the grid of threads to process data

## 2.3 Vector addition kernel

Vector addition:
- simplest possible data parallel computation
- the hello world of sequential programming
- A = B + C, with size N

CPU code example:
- allocate the memory needed for the host
    - host variables: `*_h`
    - device variables: `*_d`
- function: pointers to A, B, C
    - N the length of the vectors
    - compute the addition of n elements through a loop
    - end: C with the sum

To make it parallel, move to a device.
Multiple steps needed:
1. allocate device memory `A_d, B_d, C_d` for copies of A, B, C
2. call the kernel to launch grid of threads
3. Copy the sum `C_d` from device to the host, deallocate `*_d`
- in practice: can be inefficient because of copying

## 2.4 Device global memory and data transfer

CUDA systems today:
- hardware cards
- their own DRAM, called device global memory
    - different from other type of device mem
- vector add:
    - allocate space in the global memory
    - transfer the data from host mem to device global mem
    - execute kernel
    - transfer the result data to host mem
- cuda runtime provides API to do this (from the host)
    - CUDA API functions to allocate/free memory: `cudaMalloc` and `cudaFree`
    - transfer host->device and device->host

`cudaMalloc` params:
1. address of a pointer, point to the allocated memory of `(void **)`
    - generic function, any type of pointer
    - kernel call uses this pointer to access device mem
2. size of the data to allocate in bytes
    - example: n single precision float -> `n * sizeof(float) = n * 4`
- `cudaFree` param: the pointer `*_d`
    - does not the change the value, just reallocates to the pool

Pointers:
- location in the device global mem
- should not be dereferenced in the host code
    - doing so will result in an error
- used in kernel functions

After allocating the memory, we can move the data on he device.
`cudaMemcpy` function has 4 params:
1. pointer to destination to copy to
2. pointer to the source data
3. type of memory of the copy: host->host, host->device, device->host, device->device
    - cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost
    - can copy from one address to another on the same device

Stub code for the vector add:
```c
void vecAdd(float* A_h, float* B_h, float* C_h, int n) {
    int size = n*sizeof(float);
    float *A_d *B_d, *C_d;

    // Part 1: Allocate device memory for A, B, and C
    cudaMalloc((void**) &A_d, size);
    cudaMalloc((void**) &B_d, size);
    cudaMalloc((void**) &C_d, size);
    // Copy A and B to device memory
    cudaMemcpy(A_d, A_h, size, cudaMemcpyHostToDevice);
    cudaMemcpy(B_d, B_h, size, cudaMemcpyHostToDevice);

    // Part 2: Call kernel – to launch a grid of threads
    // to perform the actual vector addition
    vecAddKernel<<<ceil(n/256.0), 256>>>>(A_d, B_d, C_d, n);

    // Part 3: Copy C from the device memory
    cudaMemcpy(C_h, C_d, size, cudaMemcpyDeviceToHost);
    // Free device vectors
    cudaFree(A_d);
    cudaFree(B_d);
    cudaFree(C_d);
}
```

Error handling in CUDA:
- CUDA API return flags if error occurs
- mostly due to arguments used in the functions
- cudaMalloc should be surrounded with the code for error checking
    - in case of error, print the error message
- useful for debugging too; advised to use a C macro

## 2.5 Kernel functions and threading

CUDA C kernel function:
- executed by all threads (same code)
- CUDA is SPMD programming style
    - not SIMD: SIMD = same instruction, SPMD = same program
- at kernel call, CUDA runtime launches a grid of thread
- each grid is an array of thread block
    - all blocks of a grid are the same size (up to 1024 threads)
- number of thread per block specified by host code at kernel call
    - get this value with struct `blockDim (x, y, z)` of 3 dimensions
    - number of dim depends on the dim of the data: threads process the data in parallel, so follow the organization of the data
    - for `vecAdd`, only need 1 dimension
- recommended number of thread: **multiple of 32**
- `threadIdx`: unique coordinates in the block
- `blockIdx`: common coordinate for thread in the same block
    - the two combined give a unique ID per thread
    - example covers from 0 to 767: `[(0, 255), (256, 511), (512, 767]]`
    - for vecAdd: covers the first 768 iteration of the original loop
        - for larger vector, larger blocks needed

VectorAdd kernel function:
- no need for `*_h, *_d` convention, since this is device only
- `__global__`: kernel, called to generate a grid, executed on the device
    - technically through dynamic parallelism, can be called from the device
    - calling creates new grid of thread, launched on the device
- `__device__`: CUDA device function, can be called only from a kernel/device function
    - no new thread launched
- `__host__`: traditional C function only for the host
    - equivalent to using no keyword
- `__host__` and `__device__` can be combined
    - compiler generates two version
- local variable `i` is private to the thread; each thread will have one
- loop is replaced with the grid of threads: the full grid == the loop
    - loop parallelism
- if block: vector length may not be a multiple of the block size
    - vector len = 100; block = 32
    - 100 / 32 = 3.125; so for 4 launches
    - but 32 * 4 = 128! 28 threads too many

```c
__global__ void vecAddKernel(float* A, float* B, float* C, int n) {
    int i = threadIdx.x + blockDim.x * blockIdx.x;
    if (i < n) {
        C[i] = A[i] + B[i];
    }
}
```

## 2.6 Calling Kernel Functions

Calling the kernel:
- sets the grid and thread block at execution
- configuration parameter in `<<<...>>>`
    - 1st param: number of blocks in the grid
    - 2nd param: number of threads in a block
    - in the example: ceiling div to have enough blocks, 256 threads per block
    - block size should be calculated, not hard coded
- thread block execution can happen in arbitrary order
- small GPU will execute few blocks, larger GPUs more blocks
- example overhead comes from allocation and copying the data
    - application must be more intensive such that overhead is worth it
    - keep data in the device memory across kernel invocations

## 2.7 Compilation

- CUDA C uses extension, can't be compiled by C compiler
- nvcc can compile host code (AOT) and device code into PTX
    - ptx is further compiled by a runtime
