"""
Setup script for Quanta-Decode: Microscaled NVFP4 GEMV & Adaptive Speculative Serving.
"""

import os
import sys
from setuptools import setup, find_packages

ext_modules = []
cmdclass = {}

try:
    import torch
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME

    if CUDA_HOME is not None and torch.cuda.is_available():
        # Compilation flags targeting Blackwell (SM100/SM120) and Hopper (SM90)
        extra_compile_args = {
            "cxx": ["-O3", "-std=c++17"],
            "nvcc": [
                "-O3",
                "--use_fast_math",
                "-std=c++17",
                "-gencode=arch=compute_90,code=sm_90",   # Hopper
                "-gencode=arch=compute_100,code=sm_100", # Blackwell Datacenter
                "-gencode=arch=compute_120,code=sm_120", # Blackwell Desktop/Laptop
                "-U__CUDA_NO_HALF_OPERATORS__",
                "-U__CUDA_NO_HALF_CONVERSIONS__",
                "-U__CUDA_NO_HALF2_OPERATORS__",
            ]
        }

        ext = CUDAExtension(
            name="quanta_decode_csrc",
            sources=[
                "csrc/gemv_nvfp4_binding.cpp",
                "csrc/gemv_nvfp4_kernel.cu",
            ],
            include_dirs=["csrc/include"],
            extra_compile_args=extra_compile_args
        )
        ext_modules.append(ext)
        cmdclass["build_ext"] = BuildExtension
    else:
        print("[Quanta-Decode Notice] CUDA_HOME not detected. Installing pure Python / JIT runtime.")
except ImportError:
    print("[Quanta-Decode Notice] PyTorch not pre-installed. Native extension build deferred.")


setup(
    name="quanta_decode",
    version="1.0.0",
    author="Quanta-Decode Engineering Team",
    description="Microscaled NVFP4 GEMV & Adaptive Speculative Serving on NVIDIA Blackwell",
    packages=find_packages(),
    ext_modules=ext_modules,
    cmdclass=cmdclass,
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.4.0",
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "transformers>=4.40.0",
        "pyyaml>=6.0"
    ],
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: C++",
        "Topic :: Scientific/Engineering :: Artificial Intelligence"
    ]
)

