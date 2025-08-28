---
title: Programming Massively Parallel Processors
date: 2025-08-22
tags: [gpu, gpgpu, cuda, kernels]
---

# Chapter 4: Compute architecture and scheduling

Focus on architecture of GPUs:
- compute and memory
- optimization technique around this
- necessary to reason about kernel perf, write high perf kernels
- block scheduling, resource assignment, occupancy

## 4.1 architecture of a modern GPU

CUDA GPU architecture:
- an array of streaming multiprocessors (SM)
- each SM:
    - multiple processing units: streaming processors, or CUDA cores
    - shared control logic and memory
- example A100 GPU: 108 SM, 64 core each = 6192 cores
- each SM has tiny on-chip memory (memory)
- gigabytes of off-chip device memory (global memory), referred to as DRAM
    - since Pascal: high-bandwitdh memory (HBM)
    - DRAM modules integrated in the same package as the GPU

## 4.2 Block scheduling

On kernel call:
- CUDA runtime launches a grid of thread to execute the code
- mapping of blocks to SM: threads in the same block assigned to the same SM
- multiple blocks run on the same SM
    - example: 3 blocks per SM
    - limitations on the assignment discussed later (4.6)
- limit on the number of blocks to run on the CUDA device
    - usually, grid size >> SM
    - runtime: list of blocks to execute/assign to SMs
- block-by-block scheduling: guarantees thread in the same block run together
    - threads can interact with each other
    - sync in the same block with barrier
    - across block sync: barrier with Cooperative Groups API (some restriction here)
    - low latency shared memory can be used

## 4.3 Synchronization and transparent scalability

 Same block sync with `__syncthreads()`:
- a barrier synchronization: no one left behind
- threads in the same block wait at this location
- ensure all thread finished a phase; can continue to the next phase of the kernel
    - example: wait for all your friends before leaving a place
- threads do not arrive at the same time; some will wait longer/shorter
- `__syncthreads` must be executed by all threads in the block
    - incorrect use causes deadlocks

```c
// Problem: there are two barriers
// threads do not execute the same barrier statement
void incorrect_barrier_example(int n) {
    if (threads.Idx % 2 == 0) {
        // do something here
        __syncthreads();
    } else {
        // do something else
        __syncthreads();
    }
    // barrier should go here instead
}
```

Execution constraint:
- avoid long wait time: threads should execute close in time
- ensure resources are available to execute
- assignment to SM must simultaneous
    - execution starts only when all the resources needed are available
    - handled by the runtime
- since sync is per block, runtime can rearrange execution order
    - today: 100 of block simultaneously (probably on A100)
- transparent scalability: same application can execute on all GPUs (mobile to datacenter)

## 4.4 Warps and SIMD hardware

Execution within a block:
- threads within a block can execute in any order
- need for barrier if we want all threads to be done with a phase
- correctness of the kernel should not depend on synchronous execution

Thread scheduling:
- a block to SM
- block divided into 32-thread units (warps): the unit of thread scheduling
    - size of the warp can vary: Ampere / Hopper have 64
    - warp size is important to optimize kernels perf
- example: 3 blocks on the same SM
    - each block decomposed into warps of 32 (based on threadIdx)
    - block of 256 threads: 256 / 32 = 8 warps per blocks
    - 8 * 3 = 24 warps per SM
- thread index: warp 0 = \[0...31\], warp 1 = \[32...63\], etc...
    - warp n: \[32 * n, ..., 32 * (n + 1) - 1\]
- block size not a multiple of 32: padding of inactive threads
    - 48 threads: 32 + (16+16)
- multi-dim blocks: linearized (row-major) before warp partitioning
    - order based on (z, y, x); very similar to row-major examples in chap 3
    - 3d: start with z, then same as 2d
    - example: 2 * 8 * 4: 2 warps, `[[T[0, 0, 0], ..., T[0, 7, 3]], [T[1, 0, 0,], ..., T[1, 7, 3]]`

SM design:
- **all threads** in a warp are SIMD: at each t step, fetch-execute 1 instruction for all t_i in W
    - same instruction, different data (SIMD)
- processing blocks: n cuda cores per block, shared fetch/dispatch unit
    - A100 SM: 4 blocks of 16 cores, 64 cores per SM
- same warp == same processing block
    - all threads in a warp execute the same instruction: SIMT (threads)
    - in A100: 2 processing blocks executing the same instruction at every t
- advantage: shared control hardware (instruction fetch/dispatch unit)
    - less space needed for control unit
    - more space for throughput (cuda cores); today, up to 24k cores! (Blackwell 6000)
- warp execution is motived by von Neumann model: shared control unit, multiple ALUs
    - same instruction in the IR, different data in register they operate on (SIMD)

## 4.5 Control divergence

SIMD works well if all threads have the same execution path:
- if-else: 1 warp if, 1 warp else
- Problem with same warp, different path: HW does 1 pass per path
    - example: 1 warp, if/else both executed: one pass for the if, one pass for the else
    - threads will wait
- control divergence: divergence in execution
- HW selects the thread that execute corresponding to their path
- but cost of divergence because of extra path; inactive threads
    - Pascal and prior: sequential execution
    - Volta and forward: concurrent execution is possible (independent thread scheduling)

Divergence also from other control flow:
- for loop: not all thread execute the same number of iterations
- condition based on threadIdx will cause thread divergence
    - both for loops and if statements
- but control construct necessary: num threads multiple of 32, but data may not
    - remember vector addition, if statement
    - 1003 elements, 16 threads per block: 1024 threads, 21 inactive
    - blocks in warps of 32: divergence only in the last warp
- impact decreases as the size of the vector increases; same for 2d matrix
- because of this, cannot assume the same execution time 
    - warp barrier: `__syncwarp()`

## 4.6 Warp scheduling and latency tolerance

- usually, more threads assigned per SM than available cores
- early GPU: SM execute only 1 instruction per warp
- today: SM execute instruction for a small number of warps
- both scenarios: only subsets of all warps run
- Reason: to deal with long-latency ops, like global mem access

Latency hiding:
- say warp  must wait for a load from mem
- warp is not selected for execution; another warp, not waiting, runs
- multiple warps ready: priority system
- example: post office, person 1 must fill a form
    - while p1 fills, serve next person in line
    - when p1 is done, serve them instead of waiting the line again

HW warp scheduling:
- also helps with pielined float arithmetic, branches
- with sufficient warps: hardware always busy
- no idle time from warps ready for execution: zero-overhead thread scheduling
    - wait time hidden by execution time of other warps
- GPU HW: less cache and branch prediction than CPU

Threads implementation:
- thread: program + states of execution
- Von Neumann: code in memory, PC tracks the address of the instruction, IR the executed instruction
- Modern processors do context-switching: multiple threads share the processor
    - save/restore the PC value, contents of register and mem to suspend a thread
- saving registers content is expensive: zero-overhead scheduling
    - no extra idle cycles needed to go to sleep
    - all execution states for the warps remains in the HW registers
    - no cost of saving/restoring state

Effective latency tolerance:
- SM must have more threads assigned than executable
- maximize finding a warp ready
- example A100: 64 cores, up to 2048 threads assigned at a time
    - SM: 32x more threads assigned than cores (oversubscription)

## 4.7 Resources partitioning and occupancy

Max num warps to an SM is not always possible.
- occupancy: ratio warps/SM
- SM may not reach maximum occupancy
- SMs: registers, shared mem, thread blocks, thread slots

Dynamic partitioning:
- makes the SM flexible; many blocks with few threads, or few blocks with many threads
- example with A100: 32 blocks per SM, 64 warps per SM (2048 threads), or 1024 threads per block
    - always 2048 threads: either 2 or 32 blocks
- fixed partitioning: does not account the real HW needs
- but can lead to underutilization:
    - number of threads per block is HW dependent (A100 settings would not work on Volta GPUs)
    - threads per block not divisible by block size

Impact of other resources:
- automatic CUDA variables in registers
- some kernels use many auto variables, need more registers
- Dynamic partitioning of register in SM across threads:
    - many blocks, few registers
    - fewer blocks, more registers
- A100 example: 65,536 registers per SM
    - 100%: 2048 threads per SM
    - 65k / 2048 = 32 registers per threads
    - 64 reg/thread: only 1024 threads; occupancy of 50% at best
- compiler might do register spilling (vars in memory) to increase occupancy
    - increase the execution time: global mem access
- performance cliff: small resource increase, huge loss in perf

Dynamic partitioning has complex interactions.
- occupancy calculator to compute the number of threads running (Nsight Compute)

## 4.8 Querying device properties

How to find resources available for a device?
- necessary to properly assigned blocks or threads per SM
- compute capability of a device
    - higher compute capa. = more resources per SM
    - A100: comp. cap. 8.0
- `cudaGetDeviceCount`: returns the number of devices
    - modern systems could return 2 or more: integrated graphics
    - integrated devices for simple graphics, not great for CUDA
- `cudaGetDeviceProperties(devProp, idx)`: get properties of a device
    - `cudaDeviceProp`: C struct of properties
- some useful devProp fields:
    - maxThreadsPerBlock
    - multiProcessorCount: number of SMs
    - clockRate: clock freq of the device
    - maxThreadsDim: dim3, max num threads per dimension
        - useful for tuning systems
    - maxGridSize: dim3 also
        - check if iteration are needed or not; can we handle the full dataset
    - regsPerBlock: num reg in each SM
        - in certain compute capa, this number < available per SM
    - warpSize
