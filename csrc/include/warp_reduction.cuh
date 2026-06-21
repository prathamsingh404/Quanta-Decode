#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

namespace quanta_decode {

constexpr uint32_t FULL_WARP_MASK = 0xFFFFFFFF;
constexpr int WARP_SIZE = 32;

/**
 * @brief Sum reduction across all 32 lanes of a warp using shuffle instructions.
 * Operates in exactly log2(32) = 5 cycles with zero shared-memory overhead.
 */
__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(FULL_WARP_MASK, val, offset);
    }
    return val;
}

/**
 * @brief Sum reduction across all 32 lanes for 2 floats simultaneously.
 */
__device__ __forceinline__ void warp_reduce_sum2(float& val0, float& val1) {
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        val0 += __shfl_down_sync(FULL_WARP_MASK, val0, offset);
        val1 += __shfl_down_sync(FULL_WARP_MASK, val1, offset);
    }
}

/**
 * @brief Sum reduction across all 32 lanes for 4 floats simultaneously.
 * Ideal for M=4 decode batches.
 */
__device__ __forceinline__ void warp_reduce_sum4(
    float& v0, float& v1, float& v2, float& v3
) {
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        v0 += __shfl_down_sync(FULL_WARP_MASK, v0, offset);
        v1 += __shfl_down_sync(FULL_WARP_MASK, v1, offset);
        v2 += __shfl_down_sync(FULL_WARP_MASK, v2, offset);
        v3 += __shfl_down_sync(FULL_WARP_MASK, v3, offset);
    }
}

/**
 * @brief Sum reduction across all 32 lanes for 8 floats simultaneously.
 * Ideal for M=8 decode batches.
 */
__device__ __forceinline__ void warp_reduce_sum8(float v[8]) {
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            v[m] += __shfl_down_sync(FULL_WARP_MASK, v[m], offset);
        }
    }
}

/**
 * @brief Block-wide sum reduction across multiple warps.
 * Uses shared memory only for the warp leaders (num_warps elements).
 */
template <int NUM_WARPS>
__device__ __forceinline__ float block_reduce_sum(float val, float* smem_scratch) {
    int lane = threadIdx.x % WARP_SIZE;
    int warp_id = threadIdx.x / WARP_SIZE;

    // 1. Intra-warp reduction
    val = warp_reduce_sum(val);

    // 2. Warp leader writes to shared memory
    if (lane == 0) {
        smem_scratch[warp_id] = val;
    }
    __syncthreads();

    // 3. First warp reads from shared memory and reduces
    float block_sum = 0.0f;
    if (warp_id == 0) {
        block_sum = (lane < NUM_WARPS) ? smem_scratch[lane] : 0.0f;
        block_sum = warp_reduce_sum(block_sum);
    }

    return block_sum;
}

} // namespace quanta_decode

