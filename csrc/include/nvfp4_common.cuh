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