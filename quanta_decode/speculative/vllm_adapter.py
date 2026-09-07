"""
Quanta-Decode: vLLM Speculative Verifier & Sampler Adapter.

Provides drop-in compatibility with vLLM (vllm/model_executor/layers/sampler.py
and vllm/spec_decode/speculative_verifier.py), injecting EARS adaptive tolerance
and ReSET macro-step drift control into upstream serving pipelines.
"""

from typing import Tuple, Optional, Dict, Any, List
import torch
import torch.nn.functional as F
from quanta_decode.speculative.ears_sampler import EARSSpeculativeSampler
from quanta_decode.controllers.reset_drift_controller import ReSETDriftController


class VLLMEARSSpeculativeVerifier:
    """
    Drop-in replacement for vLLM SpeculativeVerifier.
    Intercepts speculative token verification and replaces uniform thresholding
    with EARS confidence-modulated rejection sampling.
    """
    def __init__(
        self,
        beta: float = 0.10,
        enable_reset: bool = True,
        base_temperature: float = 0.7,
        vocab_size: int = 152064
    ):
        self.sampler = EARSSpeculativeSampler(beta=beta, enable_ears=True)
        self.enable_reset = enable_reset
        if enable_reset:
            self.drift_controller = ReSETDriftController(
                base_temperature=base_temperature
            )
        else:
            self.drift_controller = None

    def verify_tokens(
        self,
        target_probs: torch.Tensor,
        draft_probs: torch.Tensor,
        draft_token_ids: torch.Tensor,
        generator: Optional[torch.Generator] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Verification method adhering directly to vLLM speculative verifier interface.

        Args:
            target_probs: [batch_size, draft_len, vocab_size]
            draft_probs: [batch_size, draft_len]
            draft_token_ids: [batch_size, draft_len]

        Returns:
            Tuple of:
            - accepted_token_ids: [batch_size, max_accepted + 1]
            - num_accepted: [batch_size]
            - is_accepted: [batch_size, draft_len] boolean mask
        """
        res = self.sampler.verify(
            target_probs=target_probs,
            draft_probs=draft_probs,
            draft_token_ids=draft_token_ids,
            generator=generator
        )

        is_accepted = res["is_accepted"]
        cum_accepted_mask = res["cum_accepted_mask"]
        num_accepted = res["num_accepted"]

        return cum_accepted_mask, num_accepted, is_accepted

    def update_temperature_post_step(
        self,
        sampled_token_probs: torch.Tensor,
        sampled_token_id: int,
        decoded_token_str: Optional[str] = None
    ) -> float:
        """
        ReSET hook called by vLLM engine at generation step completion.
        """
        if self.drift_controller is not None:
            return self.drift_controller.step(
                probs=sampled_token_probs,
                token_id=sampled_token_id,
                token_str=decoded_token_str
            )
        return 1.0


def apply_ears_patch_to_vllm_sampler(vllm_sampler_module, beta: float = 0.10):
    """
    Monkey-patch upstream vLLM sampler module at runtime.
    """
    original_verify = getattr(vllm_sampler_module, "verify_speculative_tokens", None)

    def patched_verify(target_probs, draft_probs, draft_token_ids, *args, **kwargs):
        epsilon = 1e-10
        max_target_probs, _ = torch.max(target_probs, dim=-1)
        p_target = target_probs.gather(dim=-1, index=draft_token_ids.unsqueeze(-1)).squeeze(-1)
        p_draft = torch.clamp(draft_probs, min=epsilon)

        ratio = p_target / p_draft
        tolerance = beta * (1.0 - max_target_probs)

        uniform_rand = torch.rand_like(ratio)
        adjusted_threshold = torch.clamp(uniform_rand - tolerance, min=0.0)
        is_accepted = ratio >= adjusted_threshold

        cum_accepted_mask = torch.cumprod(is_accepted.long(), dim=-1).bool()
        num_accepted = torch.sum(cum_accepted_mask.long(), dim=-1)
        return cum_accepted_mask, num_accepted

    if hasattr(vllm_sampler_module, "verify_speculative_tokens"):
        setattr(vllm_sampler_module, "verify_speculative_tokens", patched_verify)
        return True
    return False

