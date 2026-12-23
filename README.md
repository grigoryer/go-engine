## Go Engine

A Go engine written in C++17 featuring a custom neural network inference backend with all CUDA kernels implemented from scratch, without relying on cuDNN or cuBLAS. The project explores GPU acceleration, parallel computing, and inference optimization.

### Technology Stack

- C++17 (will switch to 20 soon)
- CUDA 12.9
- PyTorch (training and weight export)

### Game Configuration

- Board size: 9x9, 13x13, 19x19 (Currently Tested on 9x9)
- Ruleset: Chinese
- Komi: 7
- Ko: Simple

### Features

- Complete Go board representation
- Custom binary model serialization (GONN)
- PyTorch model training and weight export
- Persistent GPU weight allocation
- Batched CUDA convolution with shared memory tiling
- Compile-time kernel specialization for different convolution sizes
- Batch normalization and ReLU kernels
- Residual block inference with skip connections
- Reusable GPU activation buffers
- Tiled matrix multiplication with thread coarsening
- Two-stage parallel reduction for dot products
- Custom CUDA policy and value head implementations

### Planned Optimizations

- Add apple metal inference kernel version.
- Support for dynamic batch sizes.
- Eliminate redundant computations through precomputation.
- Pipeline independent GPU workloads to improve utilization.
- Fuse convolution, batch normalization, and activation kernels to reduce global memory traffic and kernel launch overhead.
- Benchmark custom kernels against cuBLAS and cuDNN.
- Reduce kernel launch overhead using CUDA Graphs.
- Explore mixed-precision inference and Tensor Cores.
- Fold batch normalization into convolution weights during model export.
