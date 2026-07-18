"""
Quanta-Decode: NVFP4 (E2M1) Quantization & Micro-scaling Infrastructure.

Implements NVIDIA Blackwell NVFP4 format specifications:
- 4-bit floating point (1 sign bit, 2 exponent bits, 1 mantissa bit)
- Representable values: +/- {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
- Block size 16 (Group-16): 1 FP8 E4M3 scale per 16 elements
- Global FP32 tensor scale
"""

from typing import Tuple
import torch
import torch.nn.functional as F

# Precomputed 16-element signed lookup table for E2M1
E2M1_VALUES = torch.tensor([
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
   -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
], dtype=torch.float32)

E2M1_MAGNITUDES = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
MAX_E2M1_VAL = 6.0


def quantize_scalar_e2m1(val: float) -> int:
    """Find the best 4-bit E2M1 code for a single scalar value."""
    sign = 1 if val < 0 else 0
    abs_val = abs(val)
    # Find closest magnitude
    diffs = torch.abs(E2M1_MAGNITUDES - abs_val)
    idx = torch.argmin(diffs).item()
    return (sign << 3) | (idx & 0x07)


def quantize_to_nvfp4(
    tensor: torch.Tensor,
    block_size: int = 16,
    global_scale: float = 1.0
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """
    Quantize an FP32/FP16 weight matrix of shape [N, K] into NVFP4 format.

    Args:
        tensor: Weight tensor of shape [N, K]. K must be divisible by block_size (16).
        block_size: Number of elements per micro-scale block (standard = 16).
        global_scale: Global FP32 scalar factor.

    Returns:
        W_packed: torch.uint8 tensor of shape [N, K // 2], 2 nibbles per byte.
        S_block: torch.float8_e4m3fn tensor of shape [N, K // 16].
        global_scale: The FP32 global tensor scale.
    """
    assert tensor.dim() == 2, "Weight tensor must be 2D [N, K]"
    N, K = tensor.shape
    assert K % block_size == 0, f"K ({K}) must be divisible by block_size ({block_size})"

    device = tensor.device
    work_tensor = tensor.float()

    # 1. Reshape into [N, num_blocks, 16]
    num_blocks = K // block_size
    blocks = work_tensor.view(N, num_blocks, block_size)

    # 2. Compute group-16 max absolute values
    max_abs = torch.amax(torch.abs(blocks), dim=-1) # [N, num_blocks]
    # Prevent divide by zero
    max_abs = torch.clamp(max_abs, min=1e-8)

    # 3. Calculate ideal FP8 block scale: scale * 6.0 >= max_abs => scale = max_abs / 6.0
    ideal_scale = (max_abs / MAX_E2M1_VAL) / global_scale

    # Quantize block scales to FP8 E4M3
    s_block_fp8 = ideal_scale.to(torch.float8_e4m3fn)
    # Convert back to float for precise element normalization
    s_block_recon = s_block_fp8.to(torch.float32) * global_scale # [N, num_blocks]

    # 4. Normalize weights: [N, num_blocks, 16] / [N, num_blocks, 1]
    normalized = blocks / s_block_recon.unsqueeze(-1) # [N, num_blocks, 16]

    # 5. Quantize normalized values to E2M1
    # Vectorized closest match lookup
    signs = (normalized < 0).to(torch.uint8) # 1 if negative, 0 if positive
    abs_norm = torch.abs(normalized) # [N, num_blocks, 16]

    # Compare against 8 representable magnitudes
    mags = E2M1_MAGNITUDES.to(device).view(1, 1, 1, 8)
    diffs = torch.abs(abs_norm.unsqueeze(-1) - mags) # [N, num_blocks, 16, 8]
    best_idx = torch.argmin(diffs, dim=-1).to(torch.uint8) # 0..7

    nibbles = (signs << 3) | (best_idx & 0x07) # [N, num_blocks, 16], each in 0..15
    nibbles_flat = nibbles.view(N, K)

    # 6. Pack two 4-bit nibbles per byte: low nibble = even index, high nibble = odd index
    even_nibbles = nibbles_flat[:, 0::2]
    odd_nibbles = nibbles_flat[:, 1::2]
    packed = even_nibbles | (odd_nibbles << 4) # [N, K // 2]

    return packed.contiguous(), s_block_fp8.contiguous(), float(global_scale)


def dequantize_nvfp4(
    W_packed: torch.Tensor,
    S_block: torch.Tensor,
    global_scale: float = 1.0,
    dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """
    Dequantize packed NVFP4 tensor back to high precision (FP32/FP16/BF16).

    Args:
        W_packed: Packed 4-bit weights [N, K // 2], uint8.
        S_block: FP8 E4M3 block scales [N, K // 16].
        global_scale: Global FP32 scale factor.
        dtype: Output tensor dtype.

    Returns:
        Dequantized tensor of shape [N, K].
    """
    N, K_half = W_packed.shape
    K = K_half * 2
    device = W_packed.device

    # 1. Unpack nibbles
    low_nibbles = W_packed & 0x0F
    high_nibbles = (W_packed >> 4) & 0x0F

    unpacked_nibbles = torch.empty((N, K), dtype=torch.uint8, device=device)
    unpacked_nibbles[:, 0::2] = low_nibbles
    unpacked_nibbles[:, 1::2] = high_nibbles

    # 2. Extract sign and magnitude index
    signs = (unpacked_nibbles >> 3) & 1
    mag_indices = (unpacked_nibbles & 0x07).long()

    lut = E2M1_MAGNITUDES.to(device)
    raw_magnitudes = lut[mag_indices] # [N, K]

    sign_multipliers = torch.where(signs == 1, -1.0, 1.0)
    raw_weights = raw_magnitudes * sign_multipliers # [N, K]

    # 3. Apply group-16 block scale and global scale
    s_block_float = S_block.to(torch.float32) # [N, K // 16]
    # Repeat each scale 16 times along K
    scales_expanded = s_block_float.repeat_interleave(16, dim=-1) # [N, K]

    effective_scale = scales_expanded * global_scale
    reconstructed = raw_weights * effective_scale

    return reconstructed.to(dtype)


# Vectorized magnitude lookup optimization
