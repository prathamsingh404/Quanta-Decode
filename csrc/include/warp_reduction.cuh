#pragma once
#include <cuda_runtime.h>
namespace quanta_decode {
__device__ __forceinline__ float warp_reduce_sum(float val) {
 #pragma unroll
 for (int o = 16; o > 0; o /= 2) val += __shfl_down_sync(0xFFFFFFFF, val, o);
 return val;
}
}