// Exercises Chapter 3
// Last modified: 2025-08-22

// 1. row and column kernels:
// assuming that matrices are squared
__global__ void MatMulRowKernel(float* M, float* N, float* P, int width) {
    int row = blockIdx.y * blodckDim.y + threadIdx.y;

    if (row < width) {
        for (int i = 0; i < width; ++i) {
            float Pvalue = 0.;
            for (int k = 0; k < width; ++k) {
                Pvalue += M[row*width + k] * N[k*width + i];
            }
            P[row*width + i] = Pvalue;
        }
    }
}

__global__ void MatMulColKernel(float* M, float* N, float* P, int width) {
    int col = blockIdx.x * blodckDim.x + threadIdx.x;

    if (col < width) {
        for (int i = 0; i < width; ++i) {
            float Pvalue = 0.;
            for (int k = 0; k < width; ++k) {
                Pvalue += M[i*width + k] * N[k*width + col];
            }
            P[i*width + col] = Pvalue;
        }
    }
}

/* Pros and cons:
    - much less computation threads needed in both cases
    - threads must perform much more work
*/

// 2. Matrix-vector multiplication
// kernel code
__global__ void matrixVectorKernel(float* M, float* n, float* p, int width) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < width) {
        float Pvalue = 0.;
        for (int k = 0; k < width; ++k) {
            Pvalue += M[row*width + k] * n[k];
        }
        p[row] = Pvalue;
    }
}

// stub code
void matrixVector(float* M_h, float* n_h, float* p_h, int width) {
    size_t size = width * sizeof(float);
    float* M_d;
    float* n_d;
    float* p_d;

    //matrix is width*width, while the others are just width
    cudaMalloc((void**) &M_d, size*size);
    cudaMalloc((void**) &n_d, size);
    cudaMalloc((void**) &p_d, size);

    cudaMemcpy(M_d, M_h, cudaMemcpyHostToDevice);
    cudaMemcpy(n_d, n_h, cudaMemcpyHostToDevice);

    dim3 dimGrid(ceil(width/256.0), 1, 1);
    dim3 dimBlock(256, 1, 1);

    matrixVectorKernel<<<dimGrid, dimBlock>>>(M_d, n_d, p_d, width);

    cudaMemcpy(p_h, p_d, cudaMemcpyDeviceToHost);

    cudaFree(M_d);
    cudaFree(n_d);
    cudaFree(p_d);
}

// 3. CUDA kernel and host function
// a. 16x32 = 512 threads per block
// b. 48640 threads in the grid
//    19x5 = 95 blocks in the grid
//    each 512 threads: 95 * 512 = 48640 threads
// c. 19x5 = 95 blocks in the grid
// d. 150 * 300 = 45'000 threads
__global__ void foo_kernel(float* a, float* b, unsigned int M, unsigned int N) {
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        b[row*N + col] = a[row*N + col] / 2.1f + 4.8f;
    }
}

void foo(float* a_d, float* b_d) {
    unisgned int M = 150;
    unsigned int N = 300;
    // block size: 16x32
    dim3 bd(16, 32); 

    // grid size: 19x5
    // (300 - 1)/16 + 1 = 299 / 16 + 1 = 18 + 1 = 19
    // (150 - 1)/32 + 1 = 149 / 32 + 1 = 4 + 1 = 5
    dim3 gd((N - 1)/16 + 1, (M - 1)/32 + 1); 

    foo_kernel<<<gd, bd>>>(a_d, b_d, M, N);
}

/* 4. 2D matrix M with width = 400, height = 500. Stored as a 1d array.
*     Index for the item at row=20, col=10:
*  a. row-major: row*width + col
*     M[20][10] -> M[20*400 + 10]
*  b. column-major: col*height + row
*     M[20][10] -> M[10*500 + 20]
*/

/* 5. 3D tensor M with width  = 400, height = 500, depth = 300. Stored as a 1d array.
*     Index of the element at x=10, y=20, z=5:
*     M[5][10][20] -> M[5*400*500 + 10*400 + 20]
*                  = M[1_000_000 + 4_000 + 20]
*
*    - each image is 200_000 pixel each; skip the first 5: 200_000 * 5 = 1_000_000
*    - then, we want the 10th row: 10 * 400 = 4_000
*    - finally, go the 20th column: + 20
*/
