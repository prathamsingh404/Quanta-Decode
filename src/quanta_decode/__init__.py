"""NVFP4 packing, reference arithmetic and experimental decoding operators."""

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
from quanta_decode.speculative.vllm_adapter import (
    VLLMEARSSpeculativeVerifier,
)

