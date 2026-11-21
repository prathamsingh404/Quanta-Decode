"""Independent FP64 oracles for validating packed weights and projections."""

import torch


def dequantize_nvfp4_ref(w_packed, s_block, s_global):
    if w_packed.ndim != 2 or w_packed.dtype != torch.uint8:
        raise ValueError("expected uint8 [N,K/2] packed weights")
    rows, pairs = w_packed.shape
    if pairs % 8 or s_block.shape != (rows, pairs // 8):
        raise ValueError("one block scale is required per 16 weights")
    if s_block.dtype != torch.float8_e4m3fn or s_block.device != w_packed.device:
        raise ValueError("expected E4M3FN scales on the payload device")
    scale = torch.as_tensor(s_global, device=w_packed.device, dtype=torch.float32)
    if scale.ndim:
        raise ValueError("expected a scalar global scale")
    codes = torch.stack((w_packed & 15, w_packed >> 4), dim=-1).reshape(rows, pairs * 2)
    exponent = (codes >> 1) & 3
    fraction = (codes & 1).double() / 2
    raw = torch.where(exponent == 0, fraction, (1 + fraction) * (2.0 ** (exponent.double() - 1)))
    signed = torch.where(codes >= 8, -raw, raw)
    return ((signed.reshape(rows, pairs // 8, 16) * s_block.float().double().unsqueeze(-1))
            * scale.double()).reshape(rows, pairs * 2)


def ref_nvfp4_linear(x, w_packed, s_block, s_global):
    return x.double() @ dequantize_nvfp4_ref(w_packed, s_block, s_global).T
