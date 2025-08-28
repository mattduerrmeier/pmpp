# Profiling

List of things to consider when profiling kernels:
1. kernel configuration:
    - grid size
    - block size
2. hardware resources:
    - size of warps
    - max number of threads per SM
    - max number of blocks per SM
    - number of registers per SM: can limit the occupancy
