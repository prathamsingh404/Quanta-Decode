#pragma once
#include <cuda_fp16.h>

namespace quanta_decode {

// Construct IEEE binary16 bits from sign, exponent and mantissa. The E2M1
// subnormal has magnitude 0.5, which is normal in binary16.
__device__ __forceinline__ unsigned short e2m1_half_bits(unsigned int code) {
    const unsigned int mag = code & 7;
    const unsigned int normal = ((14 + (mag >> 1)) << 10) | ((mag & 1) << 9);
    return ((code & 8) << 12) | (mag < 2 ? mag * 0x3800 : normal);
}

__device__ __forceinline__ void unpack_e2m1x8_to_half2x4(unsigned int word, __half2 out[4]) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned short byte = (word >> (8 * i)) & 255;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && !defined(QUANTA_PORTABLE_UNPACK)
        unsigned int bits;
        asm("{ .reg .b8 a,b; mov.b16 {a,b}, %1; cvt.rn.f16x2.e2m1x2 %0, a; }"
            : "=r"(bits) : "h"(byte));
        out[i] = __halves2half2(__ushort_as_half(bits & 65535), __ushort_as_half(bits >> 16));
#else
        out[i] = __halves2half2(__ushort_as_half(e2m1_half_bits(byte)),
                                __ushort_as_half(e2m1_half_bits(byte >> 4)));
#endif
    }
}

__device__ __forceinline__ float e4m3fn_float(unsigned int bits) {
    const unsigned int mag = bits & 127;
    const unsigned int exp = mag >> 3;
    const unsigned int mant = mag & 7;
    float val = exp ? __uint_as_float(((exp + 120) << 23) | (mant << 20)) : mant * 0x1p-9f;
    if (mag == 127) val = __uint_as_float(0x7fc00000);
    return (bits & 128) ? -val : val;
}

__device__ __forceinline__ __half2 unpack_e4m3x2_to_half2(unsigned short pair) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && !defined(QUANTA_PORTABLE_UNPACK)
    unsigned int bits;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(bits) : "h"(pair));
    return __halves2half2(__ushort_as_half(bits & 65535), __ushort_as_half(bits >> 16));
#else
    return __floats2half2_rn(e4m3fn_float(pair & 255), e4m3fn_float(pair >> 8));
#endif
}
}  // namespace quanta_decode
