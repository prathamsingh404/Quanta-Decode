"""Measure packing error on Gaussian and checkpoint weights and verify device decoders."""
import argparse
import ctypes
import fnmatch
import json
from pathlib import Path

import torch
from quanta_decode.ops.runtime_cuda import checked, compile_image
from quanta_decode.quant import dequantize_nvfp4_ref, quantize_to_nvfp4


ROOT = Path(__file__).resolve().parents[1]
PROBE = b"""
#include "nvfp4_format.cuh"
extern "C" __global__ void decode(unsigned short* out) {
    unsigned int n = threadIdx.x;
    unsigned int word = n | ((255-n)<<8) | ((n^85)<<16) | ((n^170)<<24);
    __half2 pairs[4];
    quanta_decode::unpack_e2m1x8_to_half2x4(word, pairs);
    for (int j=0; j<4; ++j) {
        out[10*n+2*j] = __half_as_ushort(__low2half(pairs[j]));
        out[10*n+2*j+1] = __half_as_ushort(__high2half(pairs[j]));
    }
    __half2 scale = quanta_decode::unpack_e4m3x2_to_half2(n | ((255-n)<<8));
    out[10*n+8] = __half_as_ushort(__low2half(scale));
    out[10*n+9] = __half_as_ushort(__high2half(scale));
}
"""


def gpu_codes(portable):
    from cuda.bindings import driver, nvrtc

    major, minor = torch.cuda.get_device_capability()
    arch = f"sm_{major}{minor}" + ("a" if major >= 10 else "")
    flags = ["-DQUANTA_PORTABLE_UNPACK"] if portable else []
    image = compile_image(PROBE, arch, flags)
    actual = torch.empty((256, 10), device="cuda", dtype=torch.int16)
    module = checked(driver.cuModuleLoadData(image))
    try:
        kernel = checked(driver.cuModuleGetFunction(module, b"decode"))
        ptr = ctypes.c_void_p(actual.data_ptr())
        args = (ctypes.c_void_p * 1)(ctypes.addressof(ptr))
        checked(driver.cuLaunchKernel(kernel, 1, 1, 1, 256, 1, 1, 0,
                                      torch.cuda.current_stream().cuda_stream, ctypes.addressof(args), 0))
        result = actual.cpu()
    finally:
        checked(driver.cuModuleUnload(module))
    raw = torch.arange(256, dtype=torch.uint8)
    payload = torch.stack((raw, 255 - raw, raw ^ 85, raw ^ 170), 1).repeat(1, 2)
    scales = torch.ones((256, 1)).to(torch.float8_e4m3fn)
    expected = dequantize_nvfp4_ref(payload, scales, 1)[:, :8].half().view(torch.int16)
    code_errors = (expected != result[:, :8]).sum().item()
    reference = torch.stack((raw, 255 - raw), 1).view(torch.float8_e4m3fn).float().half()
    output = result[:, 8:].contiguous().view(torch.float16)
    finite = reference.isfinite()
    scale_errors = (output[finite].view(torch.int16) != reference[finite].view(torch.int16)).sum().item()
    nan_errors = (output.isnan() != reference.isnan()).sum().item()
    return dict(arch=arch, fp4_mismatches=code_errors, finite_fp8_mismatches=scale_errors,
                fp8_nan_class_mismatches=nan_errors, nvrtc=list(checked(nvrtc.nvrtcVersion())))


def measure(weight, scale_policy="absmax"):
    payload, scales, scalar = quantize_to_nvfp4(weight, scale_policy=scale_policy)
    recon = dequantize_nvfp4_ref(payload, scales, scalar)
    err = (weight.double() - recon).abs()
    nonzero = weight != 0
    block = weight.double().abs().reshape(*scales.shape, 16)
    factor = scales.float().double().unsqueeze(-1) * scalar.double()
    # Minimize squared error independently over every code at the stored scales.
    best = block.clone()
    for magnitude in (0.5, 1., 1.5, 2., 3., 4., 6.):
        best = torch.minimum(best, (block - magnitude * factor).abs())
    signal = weight.double().square().sum()
    return dict(shape=list(weight.shape), dtype=str(weight.dtype), scale_policy=scale_policy,
                global_scale=scalar.item(),
                sqnr_db=(10 * torch.log10(signal / err.square().sum())).item(),
                best_possible_db_at_stored_scales=(10 * torch.log10(signal / best.square().sum())).item(),
                suboptimal_codes=(err.reshape_as(best) != best).sum().item(),
                max_relative_error_nonzero=(err[nonzero] / weight.double().abs()[nonzero]).max().item(),
                payload_and_scales_bytes=payload.nbytes + scales.nbytes, global_scale_bytes=scalar.nbytes,
                ratio_to_fp16=(payload.nbytes + scales.nbytes) / (2 * weight.numel()),
                ratio_including_global=(payload.nbytes + scales.nbytes + scalar.nbytes) / (2 * weight.numel()))


def main():
    from safetensors import safe_open

    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--tensor", required=True)
    parser.add_argument("--tensor-glob", help="additional checkpoint projections to audit")
    parser.add_argument("--scale-policy", choices=["absmax", "min_error_neighbors"], default="min_error_neighbors")
    parser.add_argument("--extra-seeds", nargs="*", type=int, default=[])
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/checkpoint_1_report.json")
    args = parser.parse_args()
    seed = 2026
    weights = torch.randn(512, 1024, generator=torch.Generator().manual_seed(seed)).cuda()
    with safe_open(str(args.weights), framework="pt", device="cpu") as source:
        real_weights = source.get_tensor(args.tensor).cuda()
    major, minor = torch.cuda.get_device_capability()
    result = dict(torch=str(torch.__version__), torch_cuda=torch.version.cuda,
                  gpu=torch.cuda.get_device_name(), compute_capability=[major, minor],
                  checkpoint=args.weights.parent.name, tensor=args.tensor, seed=seed,
                  scale_policy=args.scale_policy, gaussian=measure(weights, args.scale_policy),
                  trained_projection=measure(real_weights, args.scale_policy),
                  absmax_reference={"gaussian": measure(weights), "trained_projection": measure(real_weights)},
                  portable=gpu_codes(True), native=gpu_codes(False) if major >= 10 else None)
    def compare(matrix):
        return {policy: measure(matrix, policy)["sqnr_db"] for policy in ("absmax", "min_error_neighbors")}
    if args.tensor_glob:
        with safe_open(str(args.weights), framework="pt", device="cpu") as source:
            keys = sorted(fnmatch.filter(source.keys(), args.tensor_glob))
            if not keys:
                parser.error("--tensor-glob matched no tensors")
            result["projection_sweep_db"] = {key: compare(source.get_tensor(key).cuda()) for key in keys}
    if args.extra_seeds:
        result["gaussian_sweep_db"] = {str(s): compare(torch.randn(
            weights.shape, generator=torch.Generator().manual_seed(s)).cuda()) for s in args.extra_seeds}
    bit_pass = all(result[name] is not None and all(result[name][k] == 0 for k in
                   ("fp4_mismatches", "finite_fp8_mismatches", "fp8_nan_class_mismatches"))
                   for name in ("native", "portable"))
    result["criteria"] = dict(bit_exact=bit_pass,
                              nearest_value=all(result[k]["suboptimal_codes"] == 0 for k in
                                                ("gaussian", "trained_projection")),
                              gaussian_sqnr_gt_21_db=result["gaussian"]["sqnr_db"] > 21,
                              storage=all(result[k]["ratio_to_fp16"] == 0.28125 for k in
                                          ("gaussian", "trained_projection")))
    result["status"] = "PASS" if all(result["criteria"].values()) else "FAIL"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return int(result["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
