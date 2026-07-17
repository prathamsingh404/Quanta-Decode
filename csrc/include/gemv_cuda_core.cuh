#pragma once

#include <cuda_runtime.h>
#include <stdint.h>
#include "nvfp4_common.cuh"
#include "warp_reduction.cuh"

namespace quanta_decode {

/**
 * @brief Decode-Specialized Small-M CUDA-Core NVFP4 GEMV Kernel
 * 
 * Bypasses Blackwell/Hopper Tensor Core tiling for M in [1, 8].
 * Dequantizes NVFP4 directly in warp registers with zero intermediate global workspace.
 * 
 * Template Parameters:
 * - M_BATCH: Batch size (1, 2, 4, 8)
 * - WARPS_PER_BLOCK: Number of warps in thread block (typically 4 or 8)
 */
template <int M_BATCH, int WARPS_PER_BLOCK = 4>
__global__ void nvfp4_gemv_cuda_core_kernel(
    const uint8_t* __restrict__ W_packed,    // [N, K / 2] (2 NVFP4 elements per byte)
    const uint8_t* __restrict__ S_block,     // [N, K / 16] (1 FP8 E4M3 scale per 16 elements)
    const float* __restrict__ X,             // [M, K] (FP32 activation)
    float* __restrict__ Y,                   // [M, N] (FP32 output)
    int N,                                   // Number of output features / rows
    int K,                                   // Hidden dimension
    float s_global                           // Global tensor scale
) {
    constexpr int THREADS_PER_WARP = 32;
    constexpr int ELEMENTS_PER_THREAD_STEP = 16; // 1 group of 16
    constexpr int ELEMENTS_PER_WARP_STEP = THREADS_PER_WARP * ELEMENTS_PER_THREAD_STEP; // 512 elements

    // Global warp ID determines the output row N
    int warp_id_in_block = threadIdx.x / THREADS_PER_WARP;
    int lane_id = threadIdx.x % THREADS_PER_WARP;
    int global_row = blockIdx.x * WARPS_PER_BLOCK + warp_id_in_block;

    if (global_row >= N) return;

    // Accumulators for M batch tokens
    float acc[M_BATCH];
    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        acc[m] = 0.0f;
    }

    // Pointers for this row
    // Each row of W has K/2 bytes.
    const uint8_t* row_W = W_packed + static_cast<size_t>(global_row) * (K / 2);
    // Each row of scales has K/16 bytes.
    const uint8_t* row_S = S_block + static_cast<size_t>(global_row) * (K / 16);

    // Cast row_W to uint32_t pointer: every 16 elements = 8 bytes = two uint32_t words
    const uint32_t* row_W_u32 = reinterpret_cast<const uint32_t*>(row_W);

    // Loop over K dimension in chunks of ELEMENTS_PER_WARP_STEP (512 elements)
    for (int k_offset = 0; k_offset < K; k_offset += ELEMENTS_PER_WARP_STEP) {
        int thread_k = k_offset + lane_id * ELEMENTS_PER_THREAD_STEP;

        if (thread_k < K) {
            // Index in uint32_t array: each uint32_t has 8 elements
            int u32_idx = (thread_k / 8);
            uint32_t w0 = row_W_u32[u32_idx];
            uint32_t w1 = row_W_u32[u32_idx + 1];

            // Scale index: 1 scale per 16 elements
            int scale_idx = thread_k / 16;
            uint8_t fp8_scale = row_S[scale_idx];

            // Dequantize 16 weights directly into warp registers
            float w_dequant[16];
            dequantize_group16_nvfp4(w0, w1, fp8_scale, s_global, w_dequant);

            // Compute FMA across batch M
            #pragma unroll
            for (int m = 0; m < M_BATCH; ++m) {
                const float* x_ptr = X + static_cast<size_t>(m) * K + thread_k;

                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    acc[m] += w_dequant[i] * x_ptr[i];
                }
            }
        }
    }

    // Inter-thread warp shuffle reduction across 32 lanes
    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        acc[m] = warp_reduce_sum(acc[m]);
    }

    // Lane 0 writes out the result for row 'global_row'
    if (lane_id == 0) {
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            Y[m * N + global_row] = acc[m];
        }
    }
}

/**
 * @brief Half-precision / BF16 Activation Variant
 */
template <int M_BATCH, int WARPS_PER_BLOCK = 4>
__global__ void nvfp4_gemv_cuda_core_fp16_kernel(
    const uint8_t* __restrict__ W_packed,
    const uint8_t* __restrict__ S_block,
    const half* __restrict__ X,
    half* __restrict__ Y,
    int N,
    int K,
    float s_global
) {
    constexpr int THREADS_PER_WARP = 32;
    constexpr int ELEMENTS_PER_THREAD_STEP = 16;
    constexpr int ELEMENTS_PER_WARP_STEP = THREADS_PER_WARP * ELEMENTS_PER_THREAD_STEP;

    int warp_id_in_block = threadIdx.x / THREADS_PER_WARP;
    int lane_id = threadIdx.x % THREADS_PER_WARP;
    int global_row = blockIdx.x * WARPS_PER_BLOCK + warp_id_in_block;

    if (global_row >= N) return;

    float acc[M_BATCH];
    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        acc[m] = 0.0f;
    }

    const uint8_t* row_W = W_packed + static_cast<size_t>(global_row) * (K / 2);
    const uint8_t* row_S = S_block + static_cast<size_t>(global_row) * (K / 16);
    const uint32_t* row_W_u32 = reinterpret_cast<const uint32_t*>(row_W);

    for (int k_offset = 0; k_offset < K; k_offset += ELEMENTS_PER_WARP_STEP) {
        int thread_k = k_offset + lane_id * ELEMENTS_PER_THREAD_STEP;

        if (thread_k < K) {
            int u32_idx = (thread_k / 8);
            uint32_t w0 = row_W_u32[u32_idx];
            uint32_t w1 = row_W_u32[u32_idx + 1];

            int scale_idx = thread_k / 16;
            uint8_t fp8_scale = row_S[scale_idx];

            float w_dequant[16];
            dequantize_group16_nvfp4(w0, w1, fp8_scale, s_global, w_dequant);

            #pragma unroll
            for (int m = 0; m < M_BATCH; ++m) {
                const half* x_ptr = X + static_cast<size_t>(m) * K + thread_k;

                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    acc[m] += w_dequant[i] * __half2float(x_ptr[i]);
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        acc[m] = warp_reduce_sum(acc[m]);
    }

    if (lane_id == 0) {
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            Y[m * N + global_row] = __float2half(acc[m]);
        }
    }
}

} // namespace quanta_decode


// 128-bit memory coalescing optimization
