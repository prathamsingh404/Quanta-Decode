"""Time the installed packed CUDA extension and a resident FP16 PyTorch baseline."""
import argparse
import json
import statistics

import torch
from quanta_decode.ops.gemv_cuda import nvfp4_gemv_small_m
from quanta_decode.quant import quantize_to_nvfp4, dequantize_nvfp4_ref


def median_us(call, repeats):
    for _ in range(10):
        call()
    samples = []
    for _ in range(repeats):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        call()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000)
    return statistics.median(samples)


def main():
    from safetensors import safe_open

    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--tensor", required=True)
    parser.add_argument("--m", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--repeats", type=int, default=50)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    with safe_open(args.weights, framework="pt", device="cpu") as source:
        weight = source.get_tensor(args.tensor).cuda()
    w, s, scalar = quantize_to_nvfp4(weight)
    scalar = scalar.item()
    # Offline reference/baseline allocation, outside both timed operations.
    dense = dequantize_nvfp4_ref(w, s, scalar).half()
    x = torch.randn(args.m, weight.shape[1], device="cuda", dtype=torch.float16)
    def packed():
        return nvfp4_gemv_small_m(w, s, x, scalar, force_native=True)
    def baseline():
        return x @ dense.T
    actual, ref = packed(), x.double() @ dequantize_nvfp4_ref(w, s, scalar).T
    torch.testing.assert_close(actual.double(), ref, rtol=0.002, atol=0.05)
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                          tensor=args.tensor, shape=list(weight.shape), m=args.m, repeats=args.repeats,
                          packed_cuda_median_us=median_us(packed, args.repeats),
                          resident_fp16_matmul_median_us=median_us(baseline, args.repeats)), indent=2))


if __name__ == "__main__":
    main()
