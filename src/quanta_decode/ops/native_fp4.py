"""Blackwell W4A4 linear projection with dynamic activation quantization."""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from threading import Lock

from quanta_decode.quant import quantize_to_nvfp4

_routes = {}
_route_lock = Lock()

def blocked_scales(scales):
    rows, cols = scales.shape
    rh, cw = triton.cdiv(rows, 128), triton.cdiv(cols, 4)
    pad = F.pad(scales.view(torch.uint8), (0, cw*4-cols, 0, rh*128-rows))
    return pad.view(rh, 4, 32, cw, 4).permute(0, 3, 2, 1, 4).contiguous().flatten()


@triton.jit
def _pack(X, GLOBAL, W, S, M, K: tl.constexpr, GROUPS: tl.constexpr, PER_ROW: tl.constexpr,
          FUSED_ROW: tl.constexpr = False):
    if FUSED_ROW:
        row = tl.full((GROUPS,), tl.program_id(0), tl.int32)
        col = tl.arange(0, GROUPS)
        group = row * (K//16) + col
    else:
        group = tl.program_id(0)*GROUPS + tl.arange(0, GROUPS)
        row = group // (K//16)
        col = group % (K//16)
    element = tl.arange(0, 16)
    x = tl.load(X + group[:, None]*16 + element[None, :], ((row < M) & (col < K//16))[:, None], 0.).to(tl.float32)
    peak = tl.max(tl.abs(x), 1)
    if FUSED_ROW:
        row_peak = tl.max(peak, 0).to(tl.float64)
        scalar = tl.where(row_peak == 0, 1., tl.maximum(row_peak/(448.*6.), 2.**-149)).to(tl.float32)
        tl.store(GLOBAL + tl.program_id(0), scalar, tl.program_id(0) < M)
        global_value = scalar.to(tl.float64)
    elif PER_ROW:
        global_value = tl.load(GLOBAL + row, row < M, 1.).to(tl.float64)
    else:
        global_value = tl.load(GLOBAL).to(tl.float64)
    scale = tl.minimum(448., peak.to(tl.float64)/(6.*global_value)).to(tl.float32).to(tl.float8e4nv)
    divisor = scale.to(tl.float32).to(tl.float64) * global_value
    z = tl.abs(x).to(tl.float64) / tl.where(divisor > 0, divisor, float("inf"))[:, None]
    mag = ((z > .25).to(tl.uint8) + (z >= .75).to(tl.uint8) + (z > 1.25).to(tl.uint8)
           + (z >= 1.75).to(tl.uint8) + (z > 2.5).to(tl.uint8) + (z >= 3.5).to(tl.uint8)
           + (z > 5.).to(tl.uint8))
    sign = ((x.to(tl.uint32, bitcast=True) >> 28) & 8).to(tl.uint8)
    even, odd = tl.split(tl.reshape(mag | sign, (GROUPS, 8, 2)))
    padded = tl.cdiv(M, 16)*16
    valid = (row < padded) & (col < K//16)
    tl.store(W + group[:, None]*8 + tl.arange(0, 8)[None, :], even | (odd << 4), valid[:, None])
    scale_index = ((((row//128*tl.cdiv(K//16, 4) + col//4)*32 + row%32)*4 + row%128//32)*4 + col%4)
    tl.store(S + scale_index, scale.to(tl.uint8, bitcast=True), valid)


def activation_global_scale(x, *, per_row=False):
    peak = x.abs().amax(dim=1 if per_row else None).double()
    return torch.where(peak == 0, 1., (peak / (448*6)).clamp_min(2.**-149)).float()


def pack_activations(x, *, per_row=False, tensor_scale=None):
    m, k = x.shape
    if tensor_scale is not None and (per_row or tensor_scale.ndim != 0 or
                                     tensor_scale.dtype != torch.float32 or tensor_scale.device != x.device):
        raise ValueError("a fixed tensor scale requires one float32 scalar on the input device")
    if tensor_scale is not None and not (torch.isfinite(tensor_scale) & (tensor_scale > 0)).item():
        raise ValueError("the supplied tensor scale must be positive and finite")
    padded = triton.cdiv(m, 16)*16
    weights = torch.empty((padded, k//2), dtype=torch.uint8, device=x.device)
    scales = torch.zeros(triton.cdiv(m, 128)*128*triton.cdiv(k//16, 4)*4, dtype=torch.uint8, device=x.device)
    # Limit live values per program; wider projections use a separate row reduction.
    if per_row and k <= 8192:
        global_scale = torch.empty(m, dtype=torch.float32, device=x.device)
        _pack[(padded,)](x.contiguous(), global_scale, weights, scales, m, k,
                         triton.next_power_of_2(k//16), True, True)
    else:
        global_scale = activation_global_scale(x, per_row=per_row) if tensor_scale is None else tensor_scale
        _pack[(triton.cdiv(padded*(k//16), 32),)](x.contiguous(), global_scale, weights, scales, m, k, 32, per_row)
    return weights, scales, global_scale


def product(xw, xs, gx, w, sw, gw, dtype):
    modes = [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise]
    layout = [F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE]
    return F.scaled_mm(xw.view(torch.float4_e2m1fn_x2), w.view(torch.float4_e2m1fn_x2).T,
                       [xs.view(torch.float8_e4m3fn), gx], modes, [sw.view(torch.float8_e4m3fn), gw],
                       modes, layout, layout, output_dtype=dtype)


@triton.jit
def _apply_row_scales(ACC, GX, GW, Y, SIZE, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    alpha = tl.load(GX + i//N, i < SIZE, 0.) * tl.load(GW)
    tl.store(Y + i, tl.load(ACC + i, i < SIZE, 0.) * alpha, i < SIZE)


class NativeFP4Linear(torch.nn.Module):
    """Store packed weights and hardware-layout scales. Accept ordinary half activations."""
    def __init__(self, layer, scale_policy, adaptive_precision=False, per_row=False):
        super().__init__()
        if layer.weight.device.type != "cuda" or torch.cuda.get_device_capability(layer.weight.device)[0] < 10:
            raise ValueError("native W4A4 requires a Blackwell CUDA GPU")
        if not hasattr(F, "scaled_mm"):
            raise RuntimeError("native W4A4 requires a PyTorch build exposing torch.nn.functional.scaled_mm")
        if layer.in_features % 32 or layer.out_features % 16:
            raise ValueError("native W4A4 requires K divisible by 32 and N divisible by 16")
        w, scales, scalar = quantize_to_nvfp4(layer.weight.detach(), scale_policy=scale_policy)
        self.register_buffer("weight_codes", w)
        self.register_buffer("scale_codes", blocked_scales(scales))
        self.register_buffer("global_scale_bits", scalar.view(torch.int32))
        self.adaptive_precision = adaptive_precision
        self.per_row = per_row
        if per_row:
            self.register_buffer("unit_scale_bits", torch.ones_like(scalar).view(torch.int32), persistent=False)
        if adaptive_precision:
            self.register_buffer("row_scales", scales.view(torch.uint8))
            self.global_value = scalar.item()
            self.register_load_state_dict_post_hook(self._restore_scale)
        self.bias = layer.bias
        self.in_features, self.out_features = layer.in_features, layer.out_features

    def _restore_scale(self, module, incompatible_keys):
        self.global_value = self.global_scale_bits.view(torch.float32).item()

    def _w4a4(self, x):
        xw, xs, gx = pack_activations(x, per_row=self.per_row)
        if self.per_row:
            return self.rowwise_product(xw, xs, gx, x.dtype)
        return product(xw, xs, gx, self.weight_codes, self.scale_codes,
                       self.global_scale_bits.view(torch.float32), x.dtype)[:x.shape[0]]

    def rowwise_product(self, codes, scales, row_scales, dtype):
        """Apply this layer's packed weight to an already packed rowwise input, before bias."""
        unit = self.unit_scale_bits.view(torch.float32)
        acc = product(codes, scales, unit, self.weight_codes, self.scale_codes, unit, torch.float32)
        out = torch.empty((row_scales.numel(), self.out_features), device=codes.device, dtype=dtype)
        _apply_row_scales[(triton.cdiv(out.numel(), 256),)](
            acc, row_scales, self.global_scale_bits.view(torch.float32), out, out.numel(), self.out_features, 256)
        return out

    def _w4a16(self, x):
        from quanta_decode.ops.gemv_cuda import nvfp4_gemv_small_m
        from quanta_decode.ops.packed_matmul import adaptive
        return adaptive(self.weight_codes, self.row_scales.view(torch.float8_e4m3fn), x,
                        self.global_value, nvfp4_gemv_small_m)

    def _choose(self, x):
        from quanta_decode.ops.packed_matmul import _measure
        key = (x.device, x.dtype, x.shape, self.weight_codes.shape, self.weight_codes.data_ptr() % 16)
        choice = _routes.get(key)
        if choice is None:
            with _route_lock, torch.cuda.device(x.device):
                choice = _routes.get(key)
                if choice is None:
                    if torch.cuda.is_current_stream_capturing():
                        raise RuntimeError("warm this projection shape before CUDA Graph capture")
                    self._w4a4(x)
                    self._w4a16(x)
                    choice = _measure(self._w4a4, (x,)) < _measure(self._w4a16, (x,))
                    _routes[key] = choice
        return self._w4a4 if choice else self._w4a16

    def forward(self, x):
        shape = x.shape
        if not shape or shape[-1] != self.in_features or x.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError("expected FP16/BF16 activations with the configured feature width")
        flat = x.reshape(-1, self.in_features)
        if not flat.shape[0]:
            return x.new_empty((*shape[:-1], self.out_features))
        run = self._choose(flat) if self.adaptive_precision else self._w4a4
        y = run(flat)
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*shape[:-1], self.out_features)
