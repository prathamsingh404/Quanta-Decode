"""Compile packaged CUDA sources for the active PyTorch device with NVRTC."""
import ctypes
from functools import lru_cache
import os
from pathlib import Path
import sysconfig

import torch

HEADERS = Path(__file__).with_name("kernels")


def checked(result):
    status, *values = result
    if int(status):
        raise RuntimeError(str(status))
    return values[0] if len(values) == 1 else values


def compile_image(source, arch, flags=()):
    from cuda.bindings import nvrtc

    include = list(Path(sysconfig.get_paths()["purelib"]).glob("nvidia/*/include"))
    include.extend(Path(os.environ[v]) / "include" for v in ("CUDA_HOME", "CUDA_PATH") if os.getenv(v))
    if Path("/usr/local/cuda/include").is_dir():
        include.append(Path("/usr/local/cuda/include"))
    options = [f"--gpu-architecture={arch}", "--std=c++17", "--generate-line-info",
               *(f"--include-path={p}" for p in (HEADERS, *include)), *flags]
    args = [f.encode() for f in options]
    prog = checked(nvrtc.nvrtcCreateProgram(source, b"quanta.cu", 0, [], []))
    try:
        status, = nvrtc.nvrtcCompileProgram(prog, len(args), args)
        if int(status):
            log = bytes(checked(nvrtc.nvrtcGetProgramLogSize(prog)))
            checked(nvrtc.nvrtcGetProgramLog(prog, log))
            raise RuntimeError(log.decode(errors="replace"))
        image = bytes(checked(nvrtc.nvrtcGetCUBINSize(prog)))
        checked(nvrtc.nvrtcGetCUBIN(prog, image))
        return image
    finally:
        checked(nvrtc.nvrtcDestroyProgram(prog))


@lru_cache(maxsize=None)
def _kernel(device, dtype, m, wide):
    from cuda.bindings import driver

    major, minor = torch.cuda.get_device_capability(device)
    arch = f"sm_{major}{minor}" + ("a" if major >= 10 else "")
    scalar = {torch.float16: "__half", torch.bfloat16: "__nv_bfloat16", torch.float32: "float"}[dtype]
    source = f'''
#include "gemv.cuh"
extern "C" __global__ void gemv(const unsigned char* w, const unsigned char* s,
    const {scalar}* x, {scalar}* y, int n, int k, float scale) {{
    quanta_decode::project<{scalar},{m},{str(wide).lower()}>(w,s,x,y,n,k,scale);
}}
'''
    module = checked(driver.cuModuleLoadData(compile_image(source.encode(), arch)))
    return module, checked(driver.cuModuleGetFunction(module, b"gemv"))


def packed_gemv(w, s, x, scale):
    from cuda.bindings import driver

    m, k = x.shape
    n = w.shape[0]
    # A contiguous uint8 slice can still begin at an unaligned storage offset.
    if w.data_ptr() % 8:
        w = w.clone()
    if x.element_size() == 2 and x.data_ptr() % 16:
        x = x.clone()
    with torch.cuda.device(x.device):
        y = x.new_empty((m, n))
        _, kernel = _kernel(x.device, x.dtype, m, k % 32 == 0 and w.data_ptr() % 16 == 0)
        stream = torch.cuda.current_stream()
        values = [ctypes.c_void_p(t.data_ptr()) for t in (w, s, x, y)]
        values.extend((ctypes.c_int(n), ctypes.c_int(k), ctypes.c_float(scale)))
        args = (ctypes.c_void_p * len(values))(*(ctypes.addressof(v) for v in values))
        checked(driver.cuLaunchKernel(kernel, (n + 3)//4, 1, 1, 128, 1, 1,
                                      0, stream.cuda_stream, ctypes.addressof(args), 0))
        for tensor in (w, s, x):
            tensor.record_stream(stream)
        return y
