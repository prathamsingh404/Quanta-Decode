"""Build the native GEMV extension when a CUDA toolkit and PyTorch are available."""
import os

from setuptools import find_packages, setup

extensions = []
commands = {}
require_cuda = os.environ.get("QUANTA_BUILD_CUDA") == "1"
try:
    import torch
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME
except ImportError:
    if require_cuda:
        raise
else:
    if require_cuda and CUDA_HOME is None:
        raise RuntimeError("QUANTA_BUILD_CUDA=1 requires a CUDA toolkit with nvcc")
    if require_cuda:
        # BuildExtension selects visible architectures or TORCH_CUDA_ARCH_LIST.
        extensions.append(CUDAExtension(
            name="quanta_decode_csrc",
            sources=["csrc/gemv_nvfp4_binding.cpp", "csrc/gemv_nvfp4_kernel.cu"],
            extra_compile_args={
                "cxx": ["/O2"] if os.name == "nt" else ["-O3"],
                "nvcc": ["-O3", "--use_fast_math", "-lineinfo",
                         "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
                         "-U__CUDA_NO_HALF2_OPERATORS__"],
            }))
        commands["build_ext"] = BuildExtension

setup(
    name="quanta_decode",
    version="1.0.0",
    description="Microscaled NVFP4 packing and experimental decode operators",
    packages=find_packages("src"),
    package_dir={"": "src"},
    package_data={"quanta_decode.ops": ["kernels/*.cuh"]},
    entry_points={"console_scripts": ["quanta-generate=quanta_decode.generate:main",
                                      "quanta-serve=quanta_decode.serve:main"]},
    ext_modules=extensions,
    cmdclass=commands,
    python_requires=">=3.10",
    install_requires=["torch>=2.4", "cuda-bindings>=12.8"],
    extras_require={
        "audit": ["pytest", "safetensors", "matplotlib"],
        "inference": ["transformers>=4.55,<5", "safetensors",
                      "nvidia-cuda-runtime; sys_platform == 'win32'",
                      "triton-windows; sys_platform == 'win32'", "triton; sys_platform == 'linux'"],
    },
)
