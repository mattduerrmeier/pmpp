# Exercises Chapter 2

1. C) `i = blockIdx.x * blockDim.x + threadIx.x`
2. C) `i = (blockIdx.x * blockDim.x + threadIdx.x) * 2`; the two items are `(i, i+1)`
3. D) `i = blockIdx.x * blockDim.x*2 + threadIdx.x`
blockDim = 4
for blockIdx in range(3):
    for threadIdx in range(blockDim):
        i = (blockIdx * blockDim + threadIdx)
        idx = (blockIdx * 2*blockDim + threadIdx)
        print(i, idx, idx+blockDim)

4. 8192, as we need 8 blocks to process all items
    - ceil(8000 / 1024)
5. D) `size = v * sizeof(int)`, v * the number of bytes needed for an int
6. D) `(void**) &A_d`, we need this to be a generic pointer to a pointer
7. C) `cudaMemcpy(A_d, A_h, 3000, cudaMemcpyHostToDevice);`, device<-host
8. C) `cudaError_t err;`
9. multiple sub question on kernel `foo_kernel`:
    1. 128 (2nd parameter)
    2. 1563 * 128 = 200'064
    3. (200'000 +  128 - 1) / 128 = 1563
    4. 200'064, all of the threads we created
    5. 200'000, only the threads for which the local `i` is smaller
10. You don't have to declare such function twice. Instead, you should both use `__device__` and `___host__` to designate that these function will run on host and on device.
