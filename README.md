# Project Quanta-Decode: Microscaled NVFP4 GEMV & Adaptive Speculative Serving

Targeting NVIDIA Blackwell (B200 / SM100 / SM120).
## 1. Problem Statement: The Small-M Tensor-Core Trap
Small verification batches (M=1 to 8) underutilize Blackwell Tensor Cores.
## 2. Stochastic Rejection Collapse
Standard speculative decoding acceptance collapses at temperature >= 0.6.
## 3. Quantization Drift
Multi-step reasoning suffers from cumulative 4-bit rounding noise.
> [!NOTE]
> Intuition: Tensor Cores are 18-wheelers carrying 128 pallets; CUDA-Cores are agile motorcycles for 1 package.
> [!NOTE]
> Intuition: EARS lets the master chef accept paprika when uncertain instead of rolling rigid dice.
> [!NOTE]
> Intuition: ReSET checks compass headings at macro-step boundaries to keep the model on track.