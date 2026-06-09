"""NVFP4 Quantization"""
import torch
E2M1_MAGNITUDES = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
MAX_E2M1_VAL = 6.0
def quantize_scalar_e2m1(val: float) -> int:
    sign = 1 if val < 0 else 0
    diffs = torch.abs(E2M1_MAGNITUDES - abs(val))
    return (sign << 3) | (torch.argmin(diffs).item() & 0x7)

# Group-16 scale calculation and block normalization
