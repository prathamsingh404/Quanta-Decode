#pragma once
#include <cuda_runtime.h>
namespace quanta_decode {
__device__ __forceinline__ float warp_reduce_sum(float val) {
 #pragma unroll
 for (int o = 16; o > 0; o /= 2) val += __shfl_down_sync(0xFFFFFFFF, val, o);
 return val;
}
}
namespace quanta_decode {
__device__ __forceinline__ void warp_reduce_sum4(float& v0, float& v1, float& v2, float& v3) {
 #pragma unroll
 for (int o = 16; o > 0; o /= 2) { v0 += __shfl_down_sync(0xFFFFFFFF, v0, o); v1 += __shfl_down_sync(0xFFFFFFFF, v1, o); v2 += __shfl_down_sync(0xFFFFFFFF, v2, o); v3 += __shfl_down_sync(0xFFFFFFFF, v3, o); }
}
}
namespace quanta_decode {
__device__ __forceinline__ void warp_reduce_sum8(float v[8]) {
 #pragma unroll
 for (int o = 16; o > 0; o /= 2) { #pragma unroll
 for(int m=0;m<8;++m) v[m] += __shfl_down_sync(0xFFFFFFFF, v[m], o); }
}
}