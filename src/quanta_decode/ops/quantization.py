"""Compatibility API for the row-major NVFP4 format."""
import torch

from quanta_decode.quant.dequant_ref import dequantize_nvfp4_ref
from quanta_decode.quant.pack_nvfp4 import MAGNITUDES, quantize_to_nvfp4 as pack, scalar_code

E2M1_MAGNITUDES = torch.tensor(MAGNITUDES)
E2M1_VALUES = torch.cat((E2M1_MAGNITUDES, -E2M1_MAGNITUDES))
MAX_E2M1_VAL = 6.0
quantize_scalar_e2m1 = scalar_code


def quantize_to_nvfp4(tensor, block_size=16, global_scale=None):
    if block_size != 16:
        raise ValueError("NVFP4 uses 16-element blocks")
    weights, scales, scalar = pack(tensor, global_scale=global_scale)
    return weights, scales, scalar.item()


def dequantize_nvfp4(W_packed, S_block, global_scale=1.0, dtype=torch.float32):
    return dequantize_nvfp4_ref(W_packed, S_block, global_scale).to(dtype)
