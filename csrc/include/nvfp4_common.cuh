#pragma once
// NVFP4 E2M1 Format Specifications
#include <cuda_runtime.h>
#include <stdint.h>
namespace quanta_decode {}
namespace quanta_decode {
__device__ __constant__ static const float E2M1_SIGNED_LUT[16] = {
  0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
 -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};
}
namespace quanta_decode {
__device__ __forceinline__ float unpack_e2m1_to_fp32(uint8_t nibble) { return E2M1_SIGNED_LUT[nibble & 0x0F]; }
}
namespace quanta_decode {
__device__ __forceinline__ float e4m3_to_fp32(uint8_t b) { uint32_t s=(b>>7)&1; uint32_t e=(b>>3)&0xF; uint32_t m=b&7; if(e==0) return (m/8.0f)*0.015625f; uint32_t f=(s<<31)|(((e-7)+127)<<23)|(m<<20); return __uint_as_float(f); }
}
namespace quanta_decode {
__device__ __forceinline__ void unpack_byte_nvfp4(uint8_t p, float& v0, float& v1) { v0 = E2M1_SIGNED_LUT[p & 0x0F]; v1 = E2M1_SIGNED_LUT[(p>>4) & 0x0F]; }
}
namespace quanta_decode {
__device__ __forceinline__ void unpack_word8_nvfp4(uint32_t w, float o[8]) { #pragma unroll
 for(int i=0;i<8;++i) o[i]=E2M1_SIGNED_LUT[(w>>(i*4))&0xF]; }
}