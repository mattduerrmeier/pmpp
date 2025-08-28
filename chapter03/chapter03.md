---
title: Programming Massively Parallel Processors
date: 2025-08-20
tags: [gpu, gpgpu, cuda, kernels]
---

# Chapter 3: Multidimensional grids and data

VectorAdd is only 1 dimensional.
We can organize threads and blocks to process multi-dim arrays.

## 3.1 Multidimensional grid organization

CUDA kernels recap:
- all threads in a grid execute the same kernel
- thread index to distinguish from each other; shared blockIdx in the same block
- hierarchy: grid = one or more blocks, block = one or more threads

Execution config:
- grid: 3d array of blocks
- block: 3d array of threads
- specified at launch in `kernelName<<<dimGrid, dimBlock>>>` (any variable names)
- both type `dim3`, vector of (x, y, z)
    - use less than 3 dimension: set a dim to 1
- config remains the same for the full execution
- for 1D grid/block, arithmetic expression is allowed: `kernelName<<<ceil(n/256.0), 256>>>`
    - uses C++ constructors mechanism, as default value for dims = 1
- in the kernel, the fields of `gridDim, blockDim` are filed
    - part of CUDA C spec, not standard variables

Range of values:
- grimDim:
    - x: 2^31-1
    - y, z: 2^16-1
- blockIdx (x, y, z) shared in a block
- `blockIdx.[x, y, z]`: from 0 to `gridDim.[x, y, z]` - 1
- total **block size** limited to 1024 threads (not the grid, the block)
    - distributed among the 3 dim
    - (32, 16, 2): allowed, but (32, 32, 2): not allowed since 32 * 32 * 2 > 1024
- grid and block can have different dimensionality

Code example:
```c
dim3 dimGrid(2, 2, 1);
dim3 dimBlocK(4, 2, 2);
kernelFunction<<<dimGrid, dimBlock>>>(args);
```

The config for this code:
- 2d grid, 2x2 (4 blocks)
    - inverse ordering: block (1, 0) is `block.Idx.y = 1, blockIdx.x = 0`
- 3d blocks, 4x2x2 (16 threads)
    - inverse ordering: thread (1, 0, 2) is `z = 1, y = 0, x = 2`
- total; 4 * 16 = 64 threads
- thread num can be in the millions

## 3.2 Mapping threads to multidimensional data

- dimensionality depends on the dim of the data
    - picture: 2d array of pixels, so 2d grid of 2d blocks
- dim of the data in reverse order

Color to grayscale example:
- 62x76 pixels (vertical y, horizontal x)
- using 16x16 blocks: ceil(62 / 16) x ceil(76 / 16) = 4x5 = 20 blocks in the grid
    - vertical coordinate: `blockIdx.y * blockDim.y + threadIdx.y`
    - horizontal coordinate: `blockIdx.x * blockDim.x + threadIdx.x`
- 4 * 16 x 5 * 16 = 64 x 80 threads needed, even though the image is 64x76
    - kernel code must check (y, x) ranges with if statements
- assuming (n, m) to track (y, x) coordinates
- image in device memory `Pin_d`, output accessible `Pout_d`

```c
dim3 dimGrid(ceil(m/16.0), ceil(n/16.0), 1);
dim3 dimBlock(16, 16, 1);
colorToGrayscaleConversion<<<dimGrid, dimblock>>>(Pin_d, Pout_d, m, n);
```
```
```

- dim of the grid depends on the input size
- 1500 x 2000 image: 94x125 dim of the grid, with 16x16 blocks

Accessing the C 2d array:
- `Pin_[j][i]`: not possible for dynamically alloc arrays
    - don't know the #columns at compile time
- solution: array must be linearized (or flatten) into 1d
- memory: arrays are always 1D
    - compiler allows for 2D syntax, but is linearized at compile time

Linearize an array:
1. row-major (C array): all elements of the same row consecutive `M[j][i]`
    - row 0, row 1, row 2, row 3
    - 1d equivalent for 4x4: `j*4 + i`
    - CUDA C uses this
2. column-major (Fortran): elements fron the same column
    - equals tranposed(row-major)
    - that's why Fortran libraries called in C ask you to transpose your data

Grayscale kernel:
- to grayscale a pixel: L = 0.21*r + 0.72*g + 0.07*b
- *if*: at least as many threads in (y, x) directions of the image
- t(0, 0) in block (1, 0):
    - threadIdx in the grid: `(1*16 + 0, 0*16+0) = (16, 0)`
    - Pout of (16, 0): `Pout[16*76 + 0] = Pout[1216]`
    - Pin of (16, 0): `Pin[16*76*3 + 0 = Pin[3648]` (starts here, read 3 bytes (r,g,b))
- 4 cases of execution, but really 2 groups:
    - blocks with all threads in range: compute the grayscale
    - blocks with some threads out of range (y, x, or both): those in range compute, the other do nothing
    - in the last corner, only 14x12 of the 16x16 threads will process a pixel

```c
// image as unsigned chars [0, 255], each pixel 3 chars since 3 channels (RGB)
__global__ void colorToGrayscaleConversion(unsigned char* Pout, unsigned char* Pin
                                           int width, int height) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (col < width && row < height) {
        // the pixel to process
        int grayOffset = row*width + col;

        // rgb image has CHANNELS x more columns that the gray scale image
        // so CHANNELS = 3
        int rgbOffset = grayOffset * CHANNELS;
        unsigned char r = Pin[rgbOffset];
        unsigned char g = Pin[rgbOffset + 1];
        unsigned char b = Pin[rgbOffset + 2];

        // rescale the values to obtain the grayscaled pixel
        Pout[grayOffset] = 0.21f*r + 0.71f*g + 0.07f*b;
    }
}
```

3d version:
- with (m, n) the cols, rows
- `int plane = blockIdx.z * blockDim.z + threadIdx.z`
    - also check that plane is in the range of the array
- `P[plane*m*n + row*m + col]`

## 3.3 Image blur: a more complex kernel

- Threads can do more than simple / trivial operations
- they can cooperate with each other

Image blurring:
- smooth out variation of pixels, but preserve key features
- used to reduce the impact of noise in an image, highlight a part
- function: weighted sum of a patch of pixels
    - take N x N patch of pixel
- normally weights on the values; here single weight
- average of 3 pixels
    - each thread: `(row-1, row, row+1) x (col-1, col, col+1)`

Kernel:
- each thread compute 1 output pixel, similar to grayscale
- same `if` verification at the beginning
- for blurRow, for blurCol, pixVal
    - keep track of pixels computed `++pixels`
- curRow < 0 and curCol < 0 in the loop: out or range neighbor pixels
    - example: for (0, 0), 5 pixels are outside: `(-1, *), (*, -1)`

## 3.4 Matrix multiplication

- important component of Basic Linear Algebra Subprograms standard (BLAS)
- used by many solvers (LU)
- used in deep learning (conv, linear, lstm, attn)

BLAS:
- standard for basic algebra operations libraries
- 3 levels of linalg functions
    - higher levels means more ops
- level 1: vector-vector ops (x + y)
- level 2: matrix-vector ops (Ax + y)
- level 3: matrix-matrix ops (AB + C)
- used as blocks for higher-level functions

Matmul:
- M @ N = P
- M in (i, j), N in (j, k), P in (i, k)
- 1 element of P: inner product of row of M and col of N
    - figure 3.10 shows this very well
- inner product/dot product of the two vectors: sum of products of individual elements

The kernel code:
- similar to gray scale, 1 thread per output point
- assuming square matrix
- 2D data, so (row,col) indices as (y, x)
    - (row, col) are the index of the output point
- `if` checks that row and col in range
- each block computes a tile of the matrix; each thread a point
- inner product: loop, accumulate the items of row * col
- accessing the element:
    - remember: 1d array, row major
    - `M[row * width + k]`, with `row*width` giving us the 0th item
    - `N[k * width + col]`, with `col` giving us the 0th item
        - next item in the column means skipping the full row
- end of loop: `P[row*width + col] = Pvalue`

```c
__global__ void MatrixMulKernel(float* M, float* N, float* P, int width) {
    // Remember that we use (y, x) coordinates (largest dim first)
    int row = blockIdx.y * blodckDim.y + threadIdx.y;
    int col = blockIdx.x * blodckDim.x + threadIdx.x;

    // are we in range
    if ((row < width) && (col < width)) {
        float Pvalue = 0;
        // to iterate over the row of M and the column of N
        for (int k = 0; k < width; ++k) {
            Pvalue += M[row*width + k] * N[k*width + col];
        }
        P[row*width+col] = Pvalue;
    }
}
```

Example image:
- matrix P 4x4
- 2x2 blocks, each block 2x2 (4 threads)
- P matrix is 4 tiles, each block computes a tile
- (row, col) access by thread (0, 0) in the loop:
    1. k=0: (0 * 4 + 0, 0 * 4 + 0) = (0, 0)
    2. k=1: (0 * 4 + 1, 1 * 4 + 0) = (1, 4)
    3. k=2: (0 * 4 + 2, 2 * 4 + 0) = (2, 8)
    4. k=3: (0 * 4 + 3, 3 * 4 + 0) = (3, 12)
- at the end, we write this in `P[row*width+col] = P[0]`
- if output matrix larger than size limits, divide into sub-matrices
    - different grid for each submatrix
    - or compute more P elements per thread
