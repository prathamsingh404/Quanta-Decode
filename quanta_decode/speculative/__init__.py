from quanta_decode.speculative.ears_sampler import EARSSpeculativeSampler
from quanta_decode.speculative.speculative_engine import SpeculativeDecodingEngine
from quanta_decode.speculative.vllm_adapter import (
    VLLMEARSSpeculativeVerifier,
    apply_ears_patch_to_vllm_sampler
)

