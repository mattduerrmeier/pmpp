// Exercises Chapter 4
// Last modified: 2025-08-26

// 1. CUDA kernel
__global__ void foo_kernel(int* a, int* b) {
    unsigned int i = blockIdx.x * blockDim.x * threadIdx.x;
    // only threads between [0, 39] UNION [104, 128]
    if (threadIdx.x < 40 || threadIdx.x >= 104) {
        b[i] = a[i] + 1;
    }

    // only even threads
    if (i % 2 == 0) {
        a[i] = b[i]*2;
    }

    for (unsigned int j = 0; j < 5 - (i%3); ++j) {
        b[i] += j;
    }
}

void foo(int* a_d, int* b_d) {
    unsigned int N = 1024;
    // 8, 128
    foo_kernel<<<(N + 128 - 1)/128, 128>>>(a_d, b_d);
}

/* a. 4 warps per block
*     - 128 threads per block
*     - 128 / 32  = 4 warps per block
*  b. 32 warps in the grid
*     - 8 blocks in the grid
*     - 4 warps per block
*     - 4 * 8 = 32 warps for the grid
*  c. line 04:
*      i. for each warp in a block (4):
*        - warp 0: threads 0 to 31; all true => active
*        - warp 1: threads 32 to 63; only true for [32, 39] => 8 running, must be active
*        - warp 2: threads 64 to 95; all false => inactive
*        - warp 3: threads 96 to 127; only true [104, 127] => 24 running, must be active
*
*        Active per block: 3 / 4 warps.
*        Active in the grid: 3 * 8 = 24 of 32.
*     ii. for each warp in a block (4):
*         - warp 0: all active => no divergence
*         - warp 1: some active => divergence
*         - warp 2: all inactive => no divergence
*         - warp 3: some active =>  divergence
*
*         Divergent per block: 2 / 4 warps.
*         Divergent in the grid: 2 * 8 = 16 of 32.
*     iii. warp 0: all active, no divergence => 100% SIMD efficiency
*     iv. warp 1: only 8 running [32, 39] of 32 => 8 / 32 = 25% SIMD efficiency
*     v. warp 3: 24 running of 32 => 75% SIMD efficiency
*  d. line 07:
*      i. for each warp in a block (4):
*      - warp 0: threads 0 to 31; true for even threads => 16 running, must be active
*      - warp 1: threads 32 to 63; true for even threads => 16 running, must be active
*      - warp 2: threads 64 to 95; true for even threads => 16 running, must be active
*      - warp 3: threads 96 to 127; true for even threads => 16 running, must be active
*
*      Active per block: 4 / 4 warps.
*      Active in the grid: 4 * 8 = 32 of 32.
*      ii. All warps are divergent, since not all threads run for each warp.
*          Divergent in the grid: 32 of 32.
*      iii. warp 0: only 16 running => 16/32 = 50% SIMD efficiency
*  e. line 09: every thread runs this line.
*     i. iterations with no divergence: the first 3
*        - (i%3): [0, 1, 2, ...] => j < [5, 4, 3], respectively
*        - all threads run iter 0, 1 and 2
*     ii. the last two iterations.
*         Only 11 threads run 5 iterations, 11 + 11 run 4, all (11 + 11 + 10) run 3.
*/

/* 2. vector addition: 20248 threads in the gird
 *    - a, b of length 2000
 *    - block size =  512; we need ceil(2000 / 512) = 4 blocks to process this addition
 *    - 512 * 4 = 2048 threads in the grid
 * 3. Only 1 warp with divergence, the 63rd one.
 *    - 32 threads per warp
 *    - 62 first warps: all good, since 32 * 62 = 1984 < 2000
 *    - 63rd warp: 16 threads < 2000, 16 others are out of bound => divergence
 *    - 64 warp: all threads > 2000, 32 out of bound
*/

/* 4. block with 8 threads executing some code before reaching a barrier
 *    - run time:  [2.0, 2.3, 3.0, 2.8, 2.4, 1.9, 2.6, 2.9]
 *    - wait time: [1.0, 0.7, 0.0, 0.2, 0.6, 1.1, 0.4, 0.1]
 *    - run time / wait time =  4.1 / 19.9 = 20.6 %
*/

/* 5. Only 32 threads in each block, leave out the synctreads instruction:
 *    Technically, all threads within a warp are always executing a common instruction at a time.
 *    We could therefore omit the barrier.
 *    However, the warp size could technically be changed in future versions,
 *    so to ensure the kernel still works in the future, we should leave it.
*/

/* 6. 1536 threads per SM or up to 4 threads blocks per SM:
 *    a. 128 * 4 = 512 threads per SM
 *    b. 256 * 4 = 1024 threads per SM
 *    c. 512 * 4 = 2048; 2048 > 1536; we need less blocks
 *       512 * 3 = 1536 threads per SM
 *    d. 1024 * 4 = 4096 > 1536; we need less blocks
 *       1024 * 1 = 1024 threads per SM
 *
 *    The best configuration is C, with 512 threads per block, and 3 blocks.
*/

/* 7. 64 blocks per SM or 2048 threads per SM:
 *    a. 8 blocks <= 64
 *       8 * 128 = 1024 threads <= 2048
 *       occupancy: 50%
 *    b. 16 blocks <= 64
 *       16 * 64 = 1024 threads <= 2048
 *       occupancy: 50%
 *    c. 32 blocks <= 64
 *       32 * 32 = 1024 threads <= 2048
 *       occupancy: 50%
 *    d. 64 blocks == 64
 *       64 * 32 = 2048 threasds == 2048
 *       occupancy: 100%
 *    e. 32 blocks <= 64
 *       32 * 64 = 2048 threads == 2048
 *       occupancy: 100%
*/

/* 8. 2048 threads or 32 blocks per SM; 64K registers per SM.
 *    a. 128 threads per block, 32 registers per thread:
 *       - 30 registers * 128 = 3840 registers per block
*        - 2048 / 128 = 16 blocks
*        - 3840 * 16 = 61440 <= 64K
*
*        This kernel can achieve full occupancy with 16 blocks.
*     b. 32 threads per block, 29 registers per thread:
*        - 32 * 29 = 928 registers per block
*        - 2048 / 32 = 64 blocks => can only fit 32 blocks!
*        - 928 * 64 = 49392 <= 64K
*
*        This kernel can't achieve full occupancy because it would need
*        64 blocks per SM, but we can only fit 32.
*        The best occupancy we can get is 50%: 1024 / 2048 threads.
*     c. 256 threads per block, 34 registers per thread:
*        - 256 * 34 = 8704 registers per block
*        - 2048 / 256 = 8 blocks
*        - 8704 * 8 = 69632 >= 64K => not enough registers, can only fit 7 blocks
*
*        This kernel can't achive full occupancy because it would need 
*        4K more registers per SM.
*        The best occupancy we can get is 87.5%: 7*256 / 2048 threads.
*/

/* 9. Multiply two 1024x1024 matrices, with 32x32 blocks.
 *    CUDA device: 512 threads per block, up to 8 block per SM.
 *    - grid size: 32 * 32 = 1024 blocks
 *    - 1024 * 1024 = 1'048'576 elements; each block computes 1024 elements
 *    - block size: 32 x 32 = 1024 threads
 *
 *    Problem: the GPU can have up to 512 threads per block, not 1024.
 *    - 512 threads: 1/2 block of 1024 threads
*/
