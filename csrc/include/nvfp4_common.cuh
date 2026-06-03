#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#include <cuda_bf16.h>
#endif
#include <stdint.h>

namespace quanta_decode {

/**
 * @brief NVFP4 (E2M1) Format Specifications
 * 
 * Each 4-bit element consists of:
 * - Bit 3 (MSB): Sign bit S (0 for +, 1 for -)
 * - Bits 2..1:   Exponent E (0 to 3)
 * - Bit 0 (LSB): Mantissa M (0 or 1)
 * 
 * Representable magnitudes:
 *  Index 0 (000b): 0.0
 *  Index 1 (001b): 0.5 (subnormal)
 *  Index 2 (010b): 1.0
 *  Index 3 (011b): 1.5
 *  Index 4 (100b): 2.0
 *  Index 5 (101b): 3.0
 *  Index 6 (110b): 4.0
 *  Index 7 (111b): 6.0
 */

// Constant register lookup table for 8 magnitudes
__device__ __constant__ static const float E2M1_MAGNITUDES[8] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f
};

// Full 16-element signed lookup table
__device__ __constant__ static const float E2M1_SIGNED_LUT[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

/**
 * @brief Unpack a single 4-bit nibble into FP32
 */
__device__ __forceinline__ float unpack_e2m1_to_fp32(uint8_t nibble) {
    // Fast register indexing without shared-memory bank conflicts
    return E2M1_SIGNED_LUT[nibble & 0x0F];
}

/**
 * @brief Decode an 8-bit FP8 E4M3 (E4M3FN) value into FP32.
 * 
 * Layout:
 * - Bit 7: Sign S
 * - Bits 6..3: Exponent E (bias 7)
 * - Bits 2..0: Mantissa M (3 bits, fraction M / 8.0)
 */
__device__ __forceinline__ float e4m3_to_fp32(uint8_t byte_val) {
    uint32_t sign = (byte_val >> 7) & 1;
    uint32_t exp  = (byte_val >> 3) & 0x0F;
    uint32_t mant = byte_val & 0x07;

    float val;
    if (exp == 0) {
        // Subnormal: (-1)^sign * 2^(-6) * (mant / 8.0)
        val = (static_cast<float>(mant) / 8.0f) * 0.015625f; // 2^-6 = 1/64 = 0.015625
    } else {
        // Normal: (-1)^sign * 2^(exp - 7) * (1.0 + mant / 8.0)
        // Fast float bit construction
        uint32_t f_sign = sign << 31;
        uint32_t f_exp  = ((exp - 7) + 127) << 23;
        uint32_t f_mant = mant << 20; // 3 bits shifted to 23-bit position
        uint32_t f_bits = f_sign | f_exp | f_mant;
        val = __uint_as_float(f_bits);
    }
    return val;
}

/**
 * @brief Unpack two NVFP4 values from 1 byte.
 */
__device__ __forceinline__ void unpack_byte_nvfp4(
    uint8_t packed_byte,
    float& v0,
    float& v1
) {
    v0 = E2M1_SIGNED_LUT[packed_byte & 0x0F];
    v1 = E2M1_SIGNED_LUT[(packed_byte >> 4) & 0x0F];
}

/**
 * @brief Unpack 8 NVFP4 values from a 32-bit packed word.
 * Stored in registers for zero-memory roundtrip FMA.
 */
__device__ __forceinline__ void unpack_word8_nvfp4(
    uint32_t packed_word,
    float out_vals[8]
) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint8_t nibble = (packed_word >> (i * 4)) & 0x0F;
        out_vals[i] = E2M1_SIGNED_LUT[nibble];
    }
}

/**
 * @brief Unpack 16 NVFP4 values (1 micro-scale group) from two 32-bit words
 * and apply the shared block scale and global scale directly in registers.
 */
__device__ __forceinline__ void dequantize_group16_nvfp4(
    uint32_t word0,
    uint32_t word1,
    uint8_t raw_fp8_scale,
    float global_scale,
    float out_vals[16]
) {
    float effective_scale = e4m3_to_fp32(raw_fp8_scale) * global_scale;

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint8_t nibble0 = (word0 >> (i * 4)) & 0x0F;
        out_vals[i] = E2M1_SIGNED_LUT[nibble0] * effective_scale;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint8_t nibble1 = (word1 >> (i * 4)) & 0x0F;
        out_vals[8 + i] = E2M1_SIGNED_LUT[nibble1] * effective_scale;
    }
}

} // namespace quanta_decode

