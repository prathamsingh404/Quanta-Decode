"""
Project Quanta-Decode: Microscaled NVFP4 GEMV & Adaptive Speculative Serving.

Targeting NVIDIA Blackwell (B200 / SM100 / SM120) and Hopper (H100 / H200).
Addresses the Small-M Tensor Core Trap, High-Temperature Rejection Collapse,
and Long-Horizon Quantization Drift.
"""

__version__ = "1.0.0"
__author__ = "Quanta-Decode Engineering Team"

from quanta_decode.ops.quantization import (
    quantize_to_nvfp4,
    dequantize_nvfp4,
    quantize_scalar_e2m1
)
from quanta_decode.ops.gemv_cuda import (
    nvfp4_gemv_small_m,
    NVFP4Linear
)
from quanta_decode.controllers.reset_drift_controller import (
    ReSETDriftController
)
from quanta_decode.controllers.entropy_tracker import (
    DeliberationEntropyTracker
)
from quanta_decode.speculative.ears_sampler import (
    EARSSpeculativeSampler
)
from quanta_decode.speculative.speculative_engine import (
    SpeculativeDecodingEngine
)
from quanta_decode.speculative.vllm_adapter import (
    VLLMEARSSpeculativeVerifier,
    apply_ears_patch_to_vllm_sampler
)

