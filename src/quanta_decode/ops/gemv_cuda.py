"""
Quanta-Decode: Small-M CUDA-Core NVFP4 GEMV Runner.

Specialized for batch sizes M in [1, 8] during speculative decode verification.
Bypasses Tensor Core padding and tile underutilization by computing directly on CUDA core FMAs.
"""

from typing import Optional
import torch

# Try importing the native compiled C++/CUDA extension
try:
    import quanta_decode_csrc
    _HAS_NATIVE_CUDA = True
except ImportError:
    _HAS_NATIVE_CUDA = False


def nvfp4_gemv_small_m(
    W_packed: torch.Tensor,
    S_block: torch.Tensor,
    X: torch.Tensor,
    global_scale: float = 1.0,
    force_native: bool = False
) -> torch.Tensor:
    """
    Execute Small-M NVFP4 GEMV: Y = X @ W^T

    Args:
        W_packed: Packed 4-bit weight matrix [N, K // 2], uint8 on CUDA.
        S_block: Group-16 micro-scales [N, K // 16], float8_e4m3fn on CUDA.
        X: Activation tensor [M, K], FP32, BF16 or FP16 on CUDA.
           M is strictly small: M in [1, 8] (speculative decode batch).
        global_scale: FP32 global tensor scale.
        force_native: Retained for API compatibility. Both backends execute a native CUDA kernel.

    Returns:
        Y: Output tensor [M, N] with same dtype as X.
    """
    if X.ndim != 2 or W_packed.ndim != 2 or not (1 <= X.shape[0] <= 8):
        raise ValueError("expected a matrix of 1..8 activation rows and 2D weights")
    n, pairs = W_packed.shape
    if not n or not pairs or pairs % 8 or X.shape[1] != pairs * 2 or S_block.shape != (n, pairs // 8):
        raise ValueError("packed weights, scales and activation dimensions disagree")
    if not X.is_cuda or W_packed.device != X.device or S_block.device != X.device:
        raise ValueError("packed operator requires tensors on one CUDA device")
    if not all(t.is_contiguous() for t in (X, W_packed, S_block)):
        raise ValueError("packed operator requires contiguous tensors")
    if W_packed.dtype != torch.uint8 or X.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise TypeError("expected byte payload and FP32/FP16/BF16 activations")
    if S_block.dtype != torch.float8_e4m3fn:
        raise TypeError("S_block must contain row-major E4M3FN scales")
    if not _HAS_NATIVE_CUDA or X.dtype == torch.bfloat16:
        from quanta_decode.ops.runtime_cuda import packed_gemv
        return packed_gemv(W_packed, S_block, X, global_scale)
    return quanta_decode_csrc.nvfp4_gemv_forward(
        W_packed, S_block.view(torch.uint8), X, float(global_scale)
    )


@torch.library.custom_op("quanta_decode::nvfp4_gemv_small_m", mutates_args=(), device_types="cuda")
def packed_projection(weights: torch.Tensor, scales: torch.Tensor, x: torch.Tensor,
                      global_scale: float) -> torch.Tensor:
    return nvfp4_gemv_small_m(weights, scales, x, global_scale)


@packed_projection.register_fake
def _fake_projection(weights, scales, x, global_scale):
    return x.new_empty((x.shape[0], weights.shape[0]))


class NVFP4Linear(torch.nn.Module):
    """
    Drop-in replacement for torch.nn.Linear using Quanta-Decode NVFP4 GEMV.
    """
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        global_scale: float = 1.0,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float16
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.global_scale = float(global_scale)
        self.dtype = dtype

        if in_features <= 0 or in_features % 16 or out_features <= 0:
            raise ValueError("expected positive dimensions and complete 16-element blocks")

        self.register_buffer(
            "W_packed",
            torch.zeros((out_features, in_features // 2), dtype=torch.uint8, device=device)
        )
        self.register_buffer(
            "S_block",
            torch.zeros((out_features, in_features // 16), dtype=torch.float8_e4m3fn, device=device)
        )

        if bias:
            self.bias = torch.nn.Parameter(torch.zeros(out_features, dtype=dtype, device=device))
        else:
            self.register_parameter("bias", None)

    def get_extra_state(self):
        return {"global_scale": self.global_scale}

    def _apply(self, fn, recurse=True):
        # Move the encoded scales as bytes so module.half()/to(dtype=...)
        # convert trainable tensors without changing the storage format.
        self.S_block = self.S_block.view(torch.uint8)
        try:
            return super()._apply(fn, recurse=recurse)
        finally:
            self.S_block = self.S_block.view(torch.float8_e4m3fn)

    def set_extra_state(self, state):
        self.global_scale = float(state["global_scale"])

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Older checkpoints omitted the scale. Retain their caller-supplied scale.
        state_dict.setdefault(prefix + "_extra_state", self.get_extra_state())
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    @classmethod
    def from_float(
        cls,
        linear: torch.nn.Linear,
        global_scale: Optional[float] = None,
        scale_policy: str = "min_error_neighbors"
    ) -> "NVFP4Linear":
        """Convert a standard torch.nn.Linear to an NVFP4Linear layer."""
        from quanta_decode.quant import quantize_to_nvfp4

        module = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            bias=linear.bias is not None,
            global_scale=1.0 if global_scale is None else global_scale,
            device=linear.weight.device,
            dtype=linear.weight.dtype
        )

        W_packed, S_block, g_scale = quantize_to_nvfp4(
            linear.weight.detach(), global_scale=global_scale, scale_policy=scale_policy
        )
        module.W_packed.copy_(W_packed)
        module.S_block.copy_(S_block)
        module.global_scale = g_scale.item()

        if linear.bias is not None:
            module.bias.data.copy_(linear.bias.data)

        return module

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        if x.ndim == 0 or x.shape[-1] != self.in_features:
            raise ValueError("last input dimension must match in_features")
        x_2d = x.reshape(-1, self.in_features).contiguous()
        if x_2d.shape[0] == 0:
            return x.new_empty((*orig_shape[:-1], self.out_features))
        if x_2d.dtype == torch.float32:
            outputs = [nvfp4_gemv_small_m(self.W_packed, self.S_block, batch, self.global_scale)
                       for batch in x_2d.split(8)]
            out = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)
        else:
            from quanta_decode.ops.packed_matmul import adaptive
            out = adaptive(self.W_packed, self.S_block, x_2d, self.global_scale, nvfp4_gemv_small_m)
        if self.bias is not None:
            out = out + self.bias

        return out.view(*orig_shape[:-1], self.out_features)

