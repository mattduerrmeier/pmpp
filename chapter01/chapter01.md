---
title: Programming Massively Parallel Processors
date: 2025-08-19
tags: [gpu, gpgpu, cuda, kernels, deep learning]
---

# Chapter 1: Introduction

- since the beginning of computing: applications demand more resources than available
- applications rely on cpu speed, mem speed, mem capacity
- deep learning: even more resources than the best computers
- fueled fast advancement in computing

Microprocessors:
- 80-90s: single, central CPU, execute instructions in sequential
- rapid perf increase, cost reduction
- GFLOPS (desktop) and TFLOPS (data centers)
- benefits: better software, more functionality, better UI, better results
    - feedback lop: user gets more, demands more
- Problem: slow down since 2003 -> energy consumption, heat dissipation
- Solution: multi-core architecture, multiple simultaneous execution
    - divide the work into multiple sequences

Software:
- sequential programs, executed by Von Neuman processors
- execution: step sequentially through the code
- program counter: pointer to the next address
- software relies on hardware advances: clock speed increasing, multicore
    - same software: faster execution
    - not valid anymore, for at least a decade: single cores are not improving
- parallel programs: multiple thread cooperate to complete a task
    - the concurrent revolution: still improving
    - already done in HPC

## 1.1 Heterogeneous parallel computing

Two main strategies to improve processors:
1. multicore: increase core count
    - hyperthreading: two hardware threads
2. Many-thread: execution throughput of parallel programs
    - thread count keeps increasing
    - thread: execute simple, in-order pipelines
- GPU FLOPS / CPU FLOPS ratio keeps increasing
- tipping point: worth moving computationally intensive part to the GPU
- elevated performance enables deep learning, highly intensive parts
    - the target of parallel programs: more work, divide the work

Understanding the performance gap:
- fundamental difference in design:
    1. CPU: optimized for sequential code
        - minimize effective latency, larger chip area/power per unit
        - large caches to capture frequent data access
        - convert long mem access into short cache access
        - branch prediction to reduce latency
    2. GPU: video game demands 
        - large number of FLOPs and mem accesses per frame
        - maximize chip area and power budget
        - large number of ops for transformation / rendering
        - massive memory access per second even more important: application limited by memory delivery rates
        - move large data frame buffers <-> DRAM
- latency-oriented vs throughput-oriented
- CPU: satisfy legacy requirements, more difficult to increase memory bandwidth
    - GPU: 10x CPU memory bandwidth
- price of power and area: reducing latency > reducing throughput
    - double throughput: 2x ALU, 2x area and power consumption
    - reducing latency of ALU: more than 4x the current, more than 2x the area
- GPU solution: optimize for throughput of massive num threads instead of latency
    - saves area and power
    - more ALU on a chip to increase throughput, more memory channel

GPU software:
- write for large number of threads
- small cache memories, to avoid going to DRAM
- GPU are parallel, throughput computing devices
- few threads, lower operation latencies -> better perf on CPU
- applications use both CPU and GPU
    - CUDA support joint execution
- parallel computing systems used to be niche; harder to justify developing for them
    - huge cluster-based machines in the early days
    - many thread GPU by Nvidia changed and popularized such devices

Hardware usability:
- 2006: very difficult to use
- graphics API to use the GPU (OpenGL, Direct3D)
    - computation as a painted pixel (GPGPU)
- 2007: CUDA release
    - software change and added hardware for parallel programming
    - GPGPU no longer through graphics
    - new programming interface for CUDA
- Note: FPGA also used as accelerators in heterogeneous computing

## 1.2 Why more speed or parallelism

Motivation:
- applications enjoy continued performance increases
- good implementation on GPU: 100x sequential execution
    - data parallelism: even 10x more
- why this increase: supercomputing applications to mass market
    - molecular biology
    - HD TV, with upsampling
    - better user interfaces
    - realistic 3d model, digital twins
    - deep learning: only possible today
        - 70s: too much data, too much compute needed
        - today: internet for the labeled data, GPU as super computer
- simulating a concurrent world, huge amount of data processed
- data management: impact of the achieved speedup

## 1.3 Speedup real applications

Expected speedup:
- speedup for system A over system B: ratio of time used by B over A
- example: A=10 seconds, B=200 seconds
    - 200 / 10 = 20 x speedup
- Amdahl's law: depends on the parallel portion of the application
    - 99% in the parallel: 100x of parallel = 50x speedup of app
    - 100x speedup: 99.9% of the application is parallel
- data access/writes to memory
    - parallelization can saturate the memory bandwidth
    - the trick: get around memory bandwidth limitations
    - get around limited on-chip mem capacity

Peach analogy:
- most applications are sequential (the pit)
    - impossible to parallelize (painful as biting into it)
    - large portion of the code, but small portion of execution of superapps
- easy to parallelize (the flesh): early graphics
    - early GPGPU programming API only covered a small part

## 1.4 Challenges in parallel programming

Parallel programming is hard:
- easy if you do not care about performance (but then why bother)
- challenging to design parallel algorithms with complexity like CPU ones

Some challenges:
1. converting the sequential to the parallel
    - work efficiency: parallel algorithms with the same level of computational complexity as sequential version
2. memory access latency / throughput
    - memory bound: limited by memory access
        - must improve memory access
    - compute bound: limited by number of instructions
3. sensitive to the input data characteristics
    - variation in size = uneven amount of work to the threads
4. parallelize with little collaboration: embarassingly parallel
    - sync needed: barrier or atomics (adds overhead)

## 1.5 Related parallel programming interfaces

Parallel programming languages and models:
1. OpenMP: shared memory multiprocessor
2. MPI: scalable cluster computing

OpenMP:
- implementation: compiler and runtime
- directives and pragmas about loops
- compiler generated parallel code
- runtime manages the threads / resources
- for CPU execution, now supports GPU
- abstracts away parallel programming details
- OpenMP requires learning about parallel programming

MPI:
- computing nodes do not share memory
- data sharing: explicit message passing
- used for HPC with 100k nodes
- hard to port application to MPI, because no shared memory
- Multi-GPU in CUDA through NCCL
- joint MPI/CUDA programming is possible

OpenCL:
- joint standard from multiple companies, similar to CUDA
- relies more on API, less on language extension
- extremely portable, as long as supports OpenCL

## 1.6 Overarching goals

1. Programming massively parallel processors:
    - developing high-perf parallel code
    - requires good conceptual understanding of parallel hardware
    - computational thinking: think the probelm for high-perf execution
    - some knowledge about the hardware is required
2. teach parallel programming for correctness
    - high performance is not enough
    - debug the code and help users is important
    - simple barrier sync, memory consistency, atomicity
3. scalability
    - future machine should run this code faster
    - how: regularize and localize memory accesses, avoid conflicts in updates
