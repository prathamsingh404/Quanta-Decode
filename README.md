# Project Quanta-Decode: Microscaled NVFP4 GEMV & Adaptive Speculative Serving

Targeting NVIDIA Blackwell (B200 / SM100 / SM120).
## 1. Problem Statement: The Small-M Tensor-Core Trap
Small verification batches (M=1 to 8) underutilize Blackwell Tensor Cores.