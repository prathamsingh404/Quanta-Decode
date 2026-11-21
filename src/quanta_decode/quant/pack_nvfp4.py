"""Pack row-major NVFP4 weights. Even K indices occupy the low nibble."""

import math

import torch


MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
MIDPOINTS = tuple((x + y) / 2 for x, y in zip(MAGNITUDES, MAGNITUDES[1:]))


def scalar_code(value: float) -> int:
    if not math.isfinite(value):
        raise ValueError("E2M1 requires a finite input")
    magnitude = abs(value)
    index = sum(magnitude > m or (magnitude == m and i % 2 == 1)
                for i, m in enumerate(MIDPOINTS))
    return index | (8 if math.copysign(1, value) < 0 else 0)


def _nearest_codes(magnitude, boundaries):
    lower = torch.bucketize(magnitude.contiguous(), boundaries, out_int32=True)
    tie_up = ((lower & 1) != 0) & (magnitude == boundaries[lower.clamp_max(6).long()])
    return (lower + tie_up).to(torch.uint8)


@torch.no_grad()
def quantize_to_nvfp4(weight: torch.Tensor, *, global_scale=None, scale_policy="absmax"):
    """Return uint8 payload, E4M3FN block scales and a scalar FP32 decode scale.

    K must be divisible by 16 for the stored format. Vectorized kernels may
    impose stronger alignment requirements. An explicit scale uses saturating
    local scales. A zero block scale represents a block of signed zeros.
    The optional min_error_neighbors policy tries the immediately adjacent
    finite E4M3 scales and keeps a change only if it reduces squared error.
    """
    if weight.ndim != 2 or not weight.numel() or weight.shape[1] % 16:
        raise ValueError("expected nonempty [N, K] weights with K divisible by 16")
    if weight.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("weights must have FP16, BF16 or FP32 dtype")
    if scale_policy not in ("absmax", "min_error_neighbors"):
        raise ValueError("unknown NVFP4 block scale policy")
    if not torch.isfinite(weight).all():
        raise ValueError("weights must be finite")
    rows, width = weight.shape
    blocks = weight.reshape(rows, width // 16, 16)
    maxima = blocks.abs().amax(dim=-1).double()
    if global_scale is None:
        peak = maxima.max()
        # The scale itself must survive conversion to FP32, even for subnormals.
        scale = torch.where(peak == 0, 1.0, (peak / (6 * 448)).clamp_min(2.0 ** -149)).float()
    else:
        scale = torch.as_tensor(global_scale, dtype=torch.float32, device=weight.device)
        if scale.ndim or not torch.isfinite(scale) or scale <= 0:
            raise ValueError("global_scale must be a positive finite FP32 scalar")

    local = (maxima / (6 * scale.double())).clamp_max(448).float().to(torch.float8_e4m3fn).contiguous()
    boundaries = maxima.new_tensor(MIDPOINTS)
    levels = maxima.new_tensor(MAGNITUDES)
    packed = torch.empty((rows, width // 2), device=weight.device, dtype=torch.uint8)
    flat_local = local.view(torch.uint8).reshape(-1)
    flat_packed = packed.view(-1, 8)
    # Bound scratch storage during offline conversion of full LLM projections.
    for start, values in enumerate(blocks.reshape(-1, 16).split(32768)):
        section = slice(start * 32768, start * 32768 + len(values))
        original = flat_local[section]
        magnitudes = values.abs().double()

        def encode(scale_bytes):
            factor = scale_bytes.view(torch.float8_e4m3fn).float().double()[:, None] * scale.double()
            divisor = torch.where(factor == 0, float("inf"), factor)
            indices = _nearest_codes(magnitudes / divisor, boundaries)
            return indices, factor

        codes, factor = encode(original)
        if scale_policy == "min_error_neighbors":
            best_bytes = original
            best_error = (magnitudes - levels[codes.long()] * factor).square().sum(-1)
            for direction in (-1, 1):
                candidate = (original.int() + direction).clamp(0, 126).byte()
                indices, factor = encode(candidate)
                error = (magnitudes - levels[indices.long()] * factor).square().sum(-1)
                better = error < best_error
                best_error = torch.minimum(best_error, error)
                best_bytes = torch.where(better, candidate, best_bytes)
                codes = torch.where(better[:, None], indices, codes)
            flat_local[section] = best_bytes
        codes |= values.signbit().to(torch.uint8) << 3
        flat_packed[section] = codes[:, ::2] | (codes[:, 1::2] << 4)
    return packed, local, scale
