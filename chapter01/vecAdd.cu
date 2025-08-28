#include <stdio.h>
#include <cuda_runtime.h>
#define checkCudaError(error) check((error), __FILE__, __LINE__);

inline void check(cudaError_t error, const char* file, const int line) {
    if (error != cudaSuccess) {
        printf("%s in %s at line %d\n", cudaGetErrorString(error), file, line);
        exit(EXIT_FAILURE);
    }
}

void partialPrintResults(float* C, int n, int item_to_print) {
    printf("### Result ###\n");
    printf("First %d items:\t", item_to_print);
    for (int i = 0; i < item_to_print; i++) {
        printf("%.1f ", C[i]);
    }

    printf("\nLast %d items:\t", item_to_print);
    for (int i = (n - item_to_print); i < n; i++) {
        printf("%.1f ", C[i]);
    }
    printf("\n");
}

__global__ void vecAddKernel(float* A, float* B, float* C, int n) {
    int i = threadIdx.x + blockDim.x * blockIdx.x;
    if (i < n) {
        C[i] = A[i] = B[i];
    }
}

void vecAdd(float* A_h, float* B_h, float* C_h, int n) {
    int size = n * sizeof(float);
    float* A_d, *B_d, *C_d;

    checkCudaError(cudaMalloc((void**) &A_d, size));
    checkCudaError(cudaMalloc((void**) &B_d, size));
    checkCudaError(cudaMalloc((void**) &C_d, size));

    checkCudaError(cudaMemcpy(A_d, A_h, size, cudaMemcpyHostToDevice));
    checkCudaError(cudaMemcpy(B_d, B_h, size, cudaMemcpyHostToDevice));

    vecAddKernel<<<ceil(n/256.0), 256>>>(A_d, B_d, C_d, n);

    checkCudaError(cudaMemcpy(C_h, C_d, size, cudaMemcpyDeviceToHost));

    checkCudaError(cudaFree(A_d));
    checkCudaError(cudaFree(B_d));
    checkCudaError(cudaFree(C_d));
}

int main(int argc, char* argv[]) {
    int n = 5000;

    size_t size = n*sizeof(float);

    float* A_h = (float*) malloc(size);
    float* B_h = (float*) malloc(size);
    float* C_h = (float*) malloc(size);

    if (A_h == NULL || B_h == NULL || C_h == NULL) {
        printf("Failed to allocate host vectors\n");
        exit(EXIT_FAILURE);
    }

    for (int i = 0; i < n; i++) {
        A_h[i] = float(i);
        B_h[i] = float(i);
    }

    vecAdd(A_h, B_h, C_h, n);

    int item_to_print = 10;
    partialPrintResults(C_h, n, item_to_print);

    free(A_h);
    free(B_h);
    free(C_h);

    return 0;
}
