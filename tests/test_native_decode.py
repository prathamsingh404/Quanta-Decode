import pytest
import torch

from quanta_decode.ops.gemv_cuda import nvfp4_gemv_small_m
from quanta_decode.ops.packed_matmul import matmul
from quanta_decode.quant import quantize_to_nvfp4, ref_nvfp4_linear


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA GPU")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("k", [48, 1056])
def test_native_rows_and_tail(dtype, k):
    rng = torch.Generator(device="cuda").manual_seed(33)
    w, s, scale = quantize_to_nvfp4(torch.randn(37, k, generator=rng, device="cuda") / k**0.5)
    scale = scale.item()
    for m in range(1, 9):
        x = torch.randn(m, k, device="cuda", dtype=dtype, generator=rng)
        expected = ref_nvfp4_linear(x, w, s, scale).to(dtype)
        actual = nvfp4_gemv_small_m(w, s, x, scale)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=torch.finfo(dtype).eps * 2 + 1e-5)
        if dtype != torch.float32:
            torch.testing.assert_close(matmul(w, s, x, scale), expected,
                                       atol=2e-4, rtol=torch.finfo(dtype).eps*2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA GPU")
def test_cuda_graph_replays_updated_activation():
    w, s, scale = quantize_to_nvfp4(torch.randn(67, 64, device="cuda"))
    scale = scale.item()
    x = torch.ones(3, 64, device="cuda", dtype=torch.float16)
    nvfp4_gemv_small_m(w, s, x, scale)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = nvfp4_gemv_small_m(w, s, x, scale)
    x.mul_(2)
    graph.replay()
    torch.testing.assert_close(y, nvfp4_gemv_small_m(w, s, x, scale), rtol=0, atol=0)
    torch.testing.assert_close(y, torch.ops.quanta_decode.nvfp4_gemv_small_m(w, s, x, scale), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
                    reason="requires Blackwell native FP4 matrix multiplication")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_w4a4_activation_layout_and_projection(dtype):
    from quanta_decode.ops.native_fp4 import NativeFP4Linear, blocked_scales, pack_activations
    from quanta_decode.quant import dequantize_nvfp4_ref

    rng = torch.Generator(device="cuda").manual_seed(27)
    dense = torch.nn.Linear(128, 144, dtype=dtype, device="cuda")
    layer = NativeFP4Linear(dense, "min_error_neighbors")
    w, s, g = quantize_to_nvfp4(dense.weight.detach(), scale_policy="min_error_neighbors")
    weights = dequantize_nvfp4_ref(w, s, g)
    for m in (1, 17, 129):
        x = torch.randn(m, 128, dtype=dtype, device="cuda", generator=rng)
        x[0, :16] = -0.
        padded = torch.nn.functional.pad(x, (0, 0, 0, (-m)%16))
        codes, scales, scalar = quantize_to_nvfp4(padded)
        actual_codes, actual_scales, actual_scalar = pack_activations(x)
        torch.testing.assert_close(actual_codes, codes, rtol=0, atol=0)
        torch.testing.assert_close(actual_scales, blocked_scales(scales), rtol=0, atol=0)
        torch.testing.assert_close(actual_scalar, scalar, rtol=0, atol=0)
        activations = dequantize_nvfp4_ref(codes, scales, scalar)[:m]
        expected = (activations @ weights.T).to(dtype) + dense.bias
        torch.testing.assert_close(layer(x), expected, rtol=2*torch.finfo(dtype).eps, atol=.001)
    adaptive = NativeFP4Linear(dense, "min_error_neighbors", adaptive_precision=True)
    out = adaptive(x)
    allowed = (adaptive._w4a16(x) + dense.bias, adaptive._w4a4(x) + dense.bias)
    assert any(torch.equal(out, candidate) for candidate in allowed)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
                    reason="requires Blackwell native FP4 matrix multiplication")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_per_token_fp4_scales_ignore_other_rows(dtype):
    from quanta_decode.ops.native_fp4 import NativeFP4Linear, blocked_scales, pack_activations
    from quanta_decode.quant import dequantize_nvfp4_ref

    rng = torch.Generator(device="cuda").manual_seed(43)
    x = torch.randn(17, 96, generator=rng, dtype=dtype, device="cuda")
    x[1] = 0
    x[-1] *= 128
    packed, scales, global_scales = pack_activations(x, per_row=True)
    rows = [quantize_to_nvfp4(row[None]) for row in x]
    expected_scales = torch.cat([s.view(torch.uint8) for _, s, _ in rows])
    torch.testing.assert_close(scales, blocked_scales(expected_scales), rtol=0, atol=0)
    torch.testing.assert_close(packed[:len(x)], torch.cat([w for w, _, _ in rows]), rtol=0, atol=0)
    torch.testing.assert_close(global_scales, torch.stack([g for _, _, g in rows]), rtol=0, atol=0)
    layer = torch.nn.Linear(96, 80, dtype=dtype, device="cuda")
    native = NativeFP4Linear(layer, "min_error_neighbors", per_row=True)
    w = dequantize_nvfp4_ref(*quantize_to_nvfp4(layer.weight.detach(), scale_policy="min_error_neighbors"))
    a = torch.cat([dequantize_nvfp4_ref(*row) for row in rows])
    torch.testing.assert_close(native(x), (a @ w.T).to(dtype) + layer.bias,
                               rtol=2*torch.finfo(dtype).eps, atol=.001)
    before = native(x)[:1]
    x[1:] *= -3
    torch.testing.assert_close(native(x)[:1], before, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
                    reason="requires Blackwell")
def test_wide_row_fp4_packing_matches_single_row_oracle():
    from quanta_decode.ops.native_fp4 import pack_activations, blocked_scales

    rng = torch.Generator(device="cuda").manual_seed(23)
    x = torch.randn(2, 8224, dtype=torch.bfloat16, device="cuda", generator=rng)
    x[0] = -0.
    packed, scales, global_scales = pack_activations(x, per_row=True)
    rows = [quantize_to_nvfp4(row[None]) for row in x]
    assert torch.equal(packed[:2], torch.cat([w for w, _, _ in rows]))
    assert torch.equal(global_scales, torch.stack([g for _, _, g in rows]))
    assert torch.equal(scales, blocked_scales(torch.cat([s.view(torch.uint8) for _, s, _ in rows])))


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
                    reason="requires Blackwell")
def test_tensor_scale_replay_preserves_first_row():
    from quanta_decode.ops.native_fp4 import pack_activations

    rng = torch.Generator(device="cuda").manual_seed(19)
    x = torch.randn(4, 128, generator=rng, device="cuda", dtype=torch.float16)
    codes, scales, global_scale = pack_activations(x)
    replay = pack_activations(x, tensor_scale=global_scale)
    assert torch.equal(codes, replay[0]) and torch.equal(scales, replay[1])
    x[1:] *= 32
    assert torch.equal(pack_activations(x, tensor_scale=global_scale)[0][0], codes[0])
    with pytest.raises(ValueError, match="positive and finite"):
        pack_activations(x, tensor_scale=-global_scale)
