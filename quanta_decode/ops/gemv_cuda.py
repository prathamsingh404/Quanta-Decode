"""Small-M GEMV Runner"""
import torch
from quanta_decode.ops.quantization import dequantize_nvfp4
def nvfp4_gemv_small_m(W_packed, S_block, X, global_scale=1.0):
    W_recon = dequantize_nvfp4(W_packed, S_block, global_scale=global_scale, dtype=X.dtype)
    return torch.matmul(X, W_recon.t())
