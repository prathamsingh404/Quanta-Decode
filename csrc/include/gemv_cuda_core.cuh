#pragma once
#include 'nvfp4_common.cuh'
#include 'warp_reduction.cuh'
namespace quanta_decode {
template <int M_BATCH, int WARPS_PER_BLOCK = 4>
__global__ void nvfp4_gemv_cuda_core_kernel(const uint8_t* W, const uint8_t* S, const float* X, float* Y, int N, int K, float g) {}
}
// 512 elements per warp step unrolled across CUDA-core FMAs

// Register reuse across M batch tokens
