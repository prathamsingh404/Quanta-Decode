#pragma once
#include "nvfp4_format.cuh"
#include <cuda_bf16.h>

namespace quanta_decode {
template<class T> constexpr bool fp16_type = false;
template<> constexpr bool fp16_type<__half> = true;

// One warp computes an output row for a tile of activation rows. Each lane
// streams 32 weights and two scales. K divisible only by 16 uses 8-byte reads.
template<class T, int M, bool Wide>
__device__ void project(const unsigned char* weights, const unsigned char* scales,
                        const T* x, T* y, int n, int k, float global) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= n) return;
    const int lane = threadIdx.x & 31;
    const int width = Wide ? 32 : 16;
    float sum[M] = {};
    weights += (long long)row * (k / 2);
    scales += (long long)row * (k / 16);
    for (int col = lane * width; col < k; col += 32 * width) {
        unsigned int words[4];
        if constexpr (Wide) {
            uint4 w = *reinterpret_cast<const uint4*>(weights + col / 2);
            words[0] = w.x; words[1] = w.y; words[2] = w.z; words[3] = w.w;
        } else {
            uint2 w = *reinterpret_cast<const uint2*>(weights + col / 2);
            words[0] = w.x; words[1] = w.y;
        }
        #pragma unroll
        for (int g = 0; g < width / 16; ++g) {
            float scale = e4m3fn_float(scales[col / 16 + g]);
            float even[M] = {}, odd[M] = {};
            #pragma unroll
            for (int word = 0; word < 2; ++word) {
                __half2 values[4];
                unpack_e2m1x8_to_half2x4(words[2*g + word], values);
                #pragma unroll
                for (int m = 0; m < M; ++m) {
                    const T* a = x + (long long)m*k + col + 16*g + 8*word;
                    // Explicit vector transactions keep each lane's contiguous
                    // activation segment in registers across the four FP4 pairs.
                    uint4 packed;
                    if constexpr (sizeof(T) == 2) packed = *reinterpret_cast<const uint4*>(a);
                    #pragma unroll
                    for (int pair = 0; pair < 4; ++pair) {
                        float2 w = __half22float2(values[pair]);
                        float a0, a1;
                        if constexpr (sizeof(T) == 2) {
                            const unsigned int bits = reinterpret_cast<const unsigned int*>(&packed)[pair];
                            if constexpr (fp16_type<T>) {
                                a0 = __half2float(__ushort_as_half(bits & 65535));
                                a1 = __half2float(__ushort_as_half(bits >> 16));
                            } else {
                                a0 = __uint_as_float(bits << 16);
                                a1 = __uint_as_float(bits & 0xffff0000);
                            }
                        } else {
                            a0 = a[2*pair]; a1 = a[2*pair+1];
                        }
                        even[m] = fmaf(a0, w.x, even[m]);
                        odd[m] = fmaf(a1, w.y, odd[m]);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < M; ++m) sum[m] = fmaf(scale, even[m] + odd[m], sum[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        #pragma unroll
        for (int d = 16; d; d /= 2) sum[m] += __shfl_down_sync(0xffffffff, sum[m], d);
        if (!lane) y[(long long)m*n+row] = T(sum[m]*global);
    }
}
} // namespace quanta_decode
