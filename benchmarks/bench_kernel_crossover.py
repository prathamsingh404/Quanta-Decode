"""Time warmed kernels after flushing L2. All values come from CUDA events."""
import argparse
import json
from pathlib import Path
import statistics

import torch
from torch.nn import functional as F

from quanta_decode.ops.gemv_cuda import nvfp4_gemv_small_m
from quanta_decode.ops.native_fp4 import blocked_scales, pack_activations, product
from quanta_decode.ops.packed_matmul import adaptive, matmul, _row_tiles
from quanta_decode.quant import dequantize_nvfp4_ref, quantize_to_nvfp4


def scaled_product(w, local, global_scale, dtype):
    sw = blocked_scales(local)
    def prepare(x):
        activation = pack_activations(x)
        def multiply(args):
            return product(*args, w, sw, global_scale, dtype)[:x.shape[0]]
        return lambda: multiply(activation), lambda: multiply(pack_activations(x))
    return prepare


def median_us(call, flush, iterations):
    call()
    torch.cuda.synchronize()
    events = []
    for _ in range(iterations):
        flush.zero_()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        call()
        end.record()
        events.append((start, end))
    torch.cuda.synchronize()
    return statistics.median(s.elapsed_time(e) * 1000 for s, e in events)


def main():
    from safetensors import safe_open
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--weights")
    source.add_argument("--shape", nargs=2, type=int, metavar=("N", "K"))
    p.add_argument("--tensor")
    p.add_argument("--m", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128])
    p.add_argument("--iterations", type=int, default=200)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.iterations < 1 or min(args.m) < 1:
        p.error("positive iterations and row counts required")
    torch.manual_seed(17)
    if args.weights:
        with safe_open(args.weights, framework="pt") as source:
            weight = source.get_tensor(args.tensor).cuda()
    else:
        weight = torch.randn(*args.shape, device="cuda", dtype=torch.float16)
    w, s, scalar = quantize_to_nvfp4(weight, scale_policy="min_error_neighbors")
    shape = list(weight.shape)
    del weight
    # FP16 represents the densely stored baseline. Accuracy compares at matching precision.
    dense = torch.empty(shape, dtype=torch.float16, device="cuda")
    for start in range(0, shape[0], 256):
        dense[start:start+256] = dequantize_nvfp4_ref(w[start:start+256], s[start:start+256], scalar)
    scale = scalar.item()
    props = torch.cuda.get_device_properties(0)
    l2 = props.L2_cache_size
    flush = torch.empty(max(2*l2, 1), device="cuda", dtype=torch.uint8)
    src = torch.empty(max(4*l2, w.nbytes), device="cuda", dtype=torch.uint8)
    dst = torch.empty_like(src)
    copy_us = median_us(lambda: dst.copy_(src), flush, args.iterations)
    copy_gbs = 2*src.nbytes / copy_us / 1000
    result = dict(gpu=props.name, torch=str(torch.__version__), shape=shape, tensor=args.tensor,
                  stimulus="trained checkpoint" if args.weights else "seeded kernel inputs",
                  iterations=args.iterations, l2_flush_bytes=flush.nbytes, copy_read_write_gb_s=copy_gbs, rows=[])
    for m in args.m:
        x = torch.randn(m, shape[1], device="cuda", dtype=torch.float16)
        calls = {"cuda_core": lambda: _row_tiles(w, s, x, scale, nvfp4_gemv_small_m),
                 "tensor_core_w4a16": lambda: matmul(w, s, x, scale),
                 "adaptive": lambda: adaptive(w, s, x, scale, nvfp4_gemv_small_m),
                 "dense_fp16": lambda: x @ dense.T}
        row = dict(m=m, median_us={})
        if m <= 8:
            from cuda.bindings import driver
            from quanta_decode.ops.gemv_cuda import _HAS_NATIVE_CUDA
            from quanta_decode.ops.runtime_cuda import _kernel, checked
            if not _HAS_NATIVE_CUDA:
                _, kernel = _kernel(x.device, x.dtype, m, shape[1] % 32 == 0 and w.data_ptr() % 16 == 0)
                row["cuda_function_attributes"] = {
                    name: int(checked(driver.cuFuncGetAttribute(getattr(driver.CUfunction_attribute,
                                     "CU_FUNC_ATTRIBUTE_" + attr), kernel)))
                    for name, attr in (("registers_per_thread", "NUM_REGS"), ("local_bytes_per_thread", "LOCAL_SIZE_BYTES"),
                                       ("static_shared_bytes", "SHARED_SIZE_BYTES"))}
        ref = x.float() @ dense.float().T
        row["cosine_vs_dense"] = {}
        for name, call in calls.items():
            actual = call().float()
            score = F.cosine_similarity(actual.flatten(), ref.flatten(), dim=0).item()
            if not score > 0.9999:
                raise AssertionError(f"{name} failed correctness: {score}")
            row["cosine_vs_dense"][name] = score
            row["median_us"][name] = median_us(call, flush, args.iterations)
        try:
            native, dynamic = scaled_product(w, s, scalar, x.dtype)(x)
            row["native_w4a4_cosine_vs_dense"] = F.cosine_similarity(native().float().flatten(), ref.flatten(), dim=0).item()
            torch.testing.assert_close(native(), dynamic(), rtol=0, atol=0)
            row["median_us"]["native_w4a4_prepacked"] = median_us(native, flush, args.iterations)
            row["median_us"]["native_w4a4_dynamic"] = median_us(dynamic, flush, args.iterations)
        except (RuntimeError, AttributeError, NotImplementedError) as exc:
            row["native_w4a4_unavailable"] = str(exc)
        row["effective_gb_s"] = (w.nbytes+s.nbytes+x.nbytes+m*shape[0]*2) / row["median_us"]["cuda_core"]/1000
        row["fraction_of_copy_bandwidth"] = row["effective_gb_s"] / copy_gbs
        result["rows"].append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
