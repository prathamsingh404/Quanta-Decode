"""Checkpoint 1 regression tests. The acceptance threshold is measured separately."""
import math

import pytest
import torch

from quanta_decode.quant import dequantize_nvfp4_ref, quantize_to_nvfp4, ref_nvfp4_linear
from quanta_decode.ops.quantization import quantize_scalar_e2m1


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
CODEBOOK = (0., .5, 1., 1.5, 2., 3., 4., 6.)


@pytest.mark.parametrize("device", DEVICES)
def test_nibble_order_signed_zeros_and_midpoints(device):
    low = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5., 6.]
    weight = torch.tensor(low + [-x for x in low] + list(CODEBOOK) +
                          [-x for x in CODEBOOK], device=device).reshape(1, 32)
    expected = [0, 2, 2, 4, 4, 6, 6, 7, 8, 10, 10, 12, 12, 14, 14, 15,
                *range(8), *range(8, 16)]
    packed, local, scalar = quantize_to_nvfp4(weight, global_scale=1)
    assert packed.tolist()[0] == [a | (b << 4) for a, b in zip(expected[::2], expected[1::2])]
    assert [quantize_scalar_e2m1(v) for v in weight.flatten().tolist()] == expected
    decoded = dequantize_nvfp4_ref(packed, local, scalar)
    torch.testing.assert_close(decoded[:, 16:], weight[:, 16:].double(), rtol=0, atol=0)
    assert decoded[0, 24].signbit()
    assert not decoded[0, 16].signbit()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_independent_exhaustive_nearest_code(device, dtype):
    weight = torch.randn((128, 48), generator=torch.Generator().manual_seed(92)).to(device, dtype)
    weight = weight.T
    packed, local, scalar = quantize_to_nvfp4(weight)
    assert scalar.dtype == torch.float32 and scalar.ndim == 0
    assert scalar.item() == torch.tensor(weight.abs().max().item() / 2688, dtype=torch.float32).item()
    blocked = weight.double().reshape(48, 8, 16)
    reference_scales = (blocked.abs().amax(-1) / (6 * scalar.double())).float().to(torch.float8_e4m3fn)
    assert torch.equal(local.view(torch.uint8), reference_scales.view(torch.uint8))
    # Compare all eight reconstructed magnitudes in the original weight domain.
    # Even magnitude codes appear first, which resolves equidistant values to even.
    order = torch.tensor([0, 2, 4, 6, 1, 3, 5, 7], device=device)
    levels = torch.tensor(CODEBOOK, device=device).double()[order]
    candidates = levels * local.float().double().unsqueeze(-1) * scalar.double()
    distance = (blocked.abs().unsqueeze(-1) - candidates.unsqueeze(-2)).abs()
    expected = (order[distance.argmin(-1)] | (blocked.signbit().long() << 3)).reshape_as(weight)
    assert torch.equal(packed, (expected[:, ::2] | (expected[:, 1::2] << 4)).byte())
    x = torch.arange(128, device=device).double().reshape(1, 128)
    oracle = dequantize_nvfp4_ref(packed, local, scalar)
    torch.testing.assert_close(ref_nvfp4_linear(x, packed, local, scalar), (oracle * x).sum(-1)[None])


@pytest.mark.parametrize("device", DEVICES)
def test_zero_blocks_and_extreme_scale(device):
    zeros = torch.zeros((2, 32), device=device)
    zeros[:, 1::2] = -0.
    packed, local, scalar = quantize_to_nvfp4(zeros)
    assert torch.all(packed == 0x80) and torch.all(local.float() == 0) and scalar > 0
    weights = zeros.clone()
    weights[0, 0] = torch.finfo(torch.float32).max
    weights[1, 0] = -1e-30
    packed, local, scalar = quantize_to_nvfp4(weights)
    recon = dequantize_nvfp4_ref(packed, local, scalar)
    assert recon.isfinite().all() and local[1, 0].float() == 0 and recon[1, 0].signbit()
    weights.fill_(2.0 ** -149)
    assert quantize_to_nvfp4(weights)[2].item() > 0


@pytest.mark.parametrize("value", [math.inf, -math.inf, math.nan])
def test_nonfinite(value):
    with pytest.raises(ValueError):
        quantize_to_nvfp4(torch.full((1, 16), value))
    with pytest.raises(ValueError):
        quantize_scalar_e2m1(value)


@pytest.mark.parametrize("shape", [(16,), (1, 17), (0, 16), (2, 0)])
def test_invalid_shape(shape):
    with pytest.raises(ValueError):
        quantize_to_nvfp4(torch.zeros(shape))


def test_fp64_oracle_keeps_precision():
    raw = torch.full((1, 8), 0x77, dtype=torch.uint8)
    scale = torch.tensor([[1.125]]).to(torch.float8_e4m3fn)
    global_scale = torch.nextafter(torch.tensor(1.), torch.tensor(2.))
    recon = dequantize_nvfp4_ref(raw, scale, global_scale)
    assert recon[0, 0].item() == 6 * 1.125 * global_scale.item()
    assert recon[0, 0].item() != recon[0, 0].float().item()


@pytest.mark.parametrize("device", DEVICES)
def test_neighbor_search_preserves_format_and_improves_block_error(device):
    weight = torch.randn(96, 64, generator=torch.Generator().manual_seed(8)).T.to(device)
    baseline = quantize_to_nvfp4(weight)
    alternative = quantize_to_nvfp4(weight, scale_policy="min_error_neighbors")
    def block_sse(packed):
        return (weight - dequantize_nvfp4_ref(*packed)).reshape(-1, 16).square().sum(-1)
    before, after = block_sse(baseline), block_sse(alternative)
    assert (after <= before).all() and (after < before).any()
    assert [t.nbytes for t in baseline] == [t.nbytes for t in alternative]


def test_global_scale_survives_module_state_dict():
    from quanta_decode.ops.gemv_cuda import NVFP4Linear

    layer = NVFP4Linear.from_float(torch.nn.Linear(32, 8))
    restored = NVFP4Linear(32, 8, bias=True)
    restored.load_state_dict(layer.state_dict())
    assert restored.global_scale == layer.global_scale
    restored.half()
    assert restored.S_block.dtype == torch.float8_e4m3fn
    assert torch.equal(restored.S_block.view(torch.uint8), layer.S_block.view(torch.uint8))
    state = layer.state_dict()
    del state["_extra_state"]
    legacy = NVFP4Linear(32, 8, bias=True, global_scale=2.0)
    legacy.load_state_dict(state)
    assert legacy.global_scale == 2.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
@pytest.mark.parametrize("portable", [True, False], ids=["portable", "native"])
def test_device_format_codes(portable):
    pytest.importorskip("cuda.bindings.nvrtc")
    from scripts.checkpoint_1 import gpu_codes

    if not portable and torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("native E2M1 conversion requires Blackwell")
    result = gpu_codes(portable)
    assert result["fp4_mismatches"] == 0
    assert result["finite_fp8_mismatches"] == 0
    assert result["fp8_nan_class_mismatches"] == 0
