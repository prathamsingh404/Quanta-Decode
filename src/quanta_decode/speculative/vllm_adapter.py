"""Standalone acceptance-mask adapter for experimental tensors."""

from typing import Tuple, Optional
import torch
from quanta_decode.speculative.ears_sampler import EARSSpeculativeSampler
from quanta_decode.controllers.reset_drift_controller import ReSETDriftController


class VLLMEARSSpeculativeVerifier:
    """Single-sequence controller and batched acceptance-mask helper."""
    def __init__(
        self,
        beta: float = 0.10,
        enable_reset: bool = True,
        base_temperature: float = 0.7,
        vocab_size: int = 152064
    ):
        self.sampler = EARSSpeculativeSampler(beta=beta, enable_ears=True)
        self.enable_reset = enable_reset
        self.base_temperature = base_temperature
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
        Evaluate the experimental mask on precomputed probabilities.

        Args:
            target_probs: [batch_size, draft_len, vocab_size]
            draft_probs: [batch_size, draft_len]
            draft_token_ids: [batch_size, draft_len]

        Returns:
            Tuple of:
            - cum_accepted_mask: [batch_size, draft_len]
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
        Update this standalone controller for one completed generation step.
        """
        if self.drift_controller is not None:
            return self.drift_controller.step(
                probs=sampled_token_probs,
                token_id=sampled_token_id,
                token_str=decoded_token_str
            )
        return self.base_temperature
