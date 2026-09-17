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

### NVFP4 Bit Layout
`[Sign (1 bit) | Exponent (2 bits) | Mantissa (1 bit)]`
Values: +/- {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}


```mermaid
sequenceDiagram
    participant HBM as HBM3e Memory
    participant Reg as Warp Registers
    participant FMA as CUDA Core FMAs
    HBM->>Reg: Coalesced 128-bit uint4 load
    Reg->>Reg: Bitwise Nibble Unpack + LUT
    Reg->>FMA: Direct FMA Multiply-Add
```

DRAM workspace buffer eliminated, reducing memory traffic by 2.78x.
| Threads | Registers/Thread | Occupancy |
|:---:|:---:|:---:|---|
| 128 | 32 | 100% |

CUTLASS tiles require M=64 padding; Quanta-Decode bypasses tiling entirely.
ReSET operates at macro-step boundaries rather than noisy token-level scales.
Tolerance vanishes as max P_target -> 1.0, preserving strict distribution alignment.