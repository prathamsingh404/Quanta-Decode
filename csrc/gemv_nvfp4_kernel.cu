#include "include/gemv_cuda_core.cuh"
#include <stdexcept>
#include <string>

namespace quanta_decode {

void launch_nvfp4_gemv_fp32(
    const uint8_t* W_packed,
    const uint8_t* S_block,
    const float* X,
    float* Y,
    int M,
    int N,
    int K,
    float s_global,
    cudaStream_t stream
) {
    if (K % 16 != 0) {
        throw std::invalid_argument("K must be a multiple of 16 for NVFP4 group-16 scaling.");
    }

    constexpr int WARPS_PER_BLOCK = 4;
    constexpr int BLOCK_SIZE = WARPS_PER_BLOCK * 32;
    int num_blocks = (N + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;

    switch (M) {
        case 1:
            nvfp4_gemv_cuda_core_kernel<1, WARPS_PER_BLOCK><<<num_blocks, BLOCK_SIZE, 0, stream>>>(
                W_packed, S_block, X, Y, N, K, s_global);
            break;
        case 2:
            nvfp4_gemv_cuda_core_kernel<2, WARPS_PER_BLOCK><<<num_blocks, BLOCK_SIZE, 0, stream>>>(
                W_packed, S_block, X, Y, N, K, s_global);
            break;
        case 4:
            nvfp4_gemv_cuda_core_kernel<4, WARPS_PER_BLOCK><<<num_blocks, BLOCK_SIZE, 0, stream>>>(
                W_packed, S_block, X, Y, N, K, s_global);
            break;
        case 8:
            nvfp4_gemv_cuda_core_kernel<8, WARPS_PER_BLOCK><<<num_blocks, BLOCK_SIZE, 0, stream>>>(
                W_packed, S_block, X, Y, N, K, s_global);
            break;
        default:
            // For arbitrary small M, process tokens in chunks or fallback
            for (int m = 0; m < M; ++m) {
                const float* x_slice = X + static_cast<size_t>(m) * K;
                float* y_slice = Y + static_cast<size_t>(m) * N;
                nvfp4_gemv_cuda_core_kernel<1, WARPS_PER_BLOCK><<<num_blocks, BLOCK_SIZE, 0, stream>>>(
                    W_packed, S_block, x_slice, y_slice, N, K, s_global);
            }
            break;
    }
}

void launch_nvfp4_gemv_fp16(
    const uint8_t* W_packed,
    const uint8_t* S_block,
    const half* X,
    half* Y,
    int M,
    int N,
    int K,
    float s_global,
    cudaStream_t stream
) {
    if (K % 16 != 0) {
        throw std::invalid_argument("K must be a multiple of 16 for NVFP4 group-16 scaling.");
    }

    constexpr int WARPS_PER_BLOCK = 4;
    constexpr int BLOCK_SIZE = WARPS_PER_BLOCK * 32;
    int num_blocks = (N + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;

    switch (M) {
        case 1:
            nvfp4_gemv_cuda_core_fp16_kernel<1, WARPS_PER_BLOCK><<<num_blocks, BLOCK_SIZE, 0, stream>>>(
                W_packed, S_block, X, Y, N, K, s_global);
            break;
        case 2:
            nvfp4_gemv_cuda_core_fp16_kernel<2, WARPS_PER_BLOCK><<<num_blocks, BLOCK_SIZE, 0, stream>>>(
                W_packed, S_block, X, Y, N, K, s_global);
            break;
        case 4:
            nvfp4_gemv_cuda_core_fp16_kernel<4, WARPS_PER_BLOCK><<<num_blocks, BLOCK_SIZE, 0, stream>>>(
                W_packed, S_block, X, Y, N, K, s_global);
            break;
        case 8:
            nvfp4_gemv_cuda_core_fp16_kernel<8, WARPS_PER_BLOCK><<<num_blocks, BLOCK_SIZE, 0, stream>>>(
                W_packed, S_block, X, Y, N, K, s_global);
            break;
        default:
            for (int m = 0; m < M; ++m) {
                const half* x_slice = X + static_cast<size_t>(m) * K;
                half* y_slice = Y + static_cast<size_t>(m) * N;
                nvfp4_gemv_cuda_core_fp16_kernel<1, WARPS_PER_BLOCK><<<num_blocks, BLOCK_SIZE, 0, stream>>>(
                    W_packed, S_block, x_slice, y_slice, N, K, s_global);
            }
            break;
    }
}

} // namespace quanta_decode

