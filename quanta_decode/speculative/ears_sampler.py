"""
Quanta-Decode: Production EARS (Efficient Adaptive Rejection Sampling) Module.

Bypasses the high-temperature speculative rejection collapse by modulating
acceptance thresholds with target model step-level predictive uncertainty:
    Accept if: P_target / P_draft >= U - beta * (1 - max(P_target))
"""

from typing import Tuple, Optional, Dict, Any, List
import torch
import torch.nn.functional as F
from quanta_decode.ops.ears_triton import ears_verify_tokens_vectorized, standard_verify_tokens_vectorized


class EARSSpeculativeSampler:
    """
    Speculative Decoding Sampler with EARS Dynamic Tolerance.
    """
    def __init__(
        self,
        beta: float = 0.10,
        epsilon: float = 1e-10,
        enable_ears: bool = True
    ):
        self.beta = beta
        self.epsilon = epsilon
        self.enable_ears = enable_ears

        # Telemetry stats
        self.total_proposed_tokens = 0
        self.total_accepted_tokens = 0
        self.verification_rounds = 0
        self.history_acceptance_rates: List[float] = []

    def verify(
        self,
        target_probs: torch.Tensor,
        draft_probs: torch.Tensor,
        draft_token_ids: torch.Tensor,
        generator: Optional[torch.Generator] = None
    ) -> Dict[str, Any]:
        """
        Verify candidate draft tokens using EARS or standard rejection sampling.

        Args:
            target_probs: [B, K, V] or [B, K] target model probabilities
            draft_probs: [B, K] draft model probabilities
            draft_token_ids: [B, K] token indices
            generator: PyTorch random generator

        Returns:
            Dictionary containing acceptance masks, accepted token count, and telemetry.
        """
        B, K = draft_token_ids.shape
        self.verification_rounds += B
        self.total_proposed_tokens += (B * K)

        if self.enable_ears:
            is_acc, cum_acc, num_acc, tolerances = ears_verify_tokens_vectorized(
                target_probs=target_probs,
                draft_probs=draft_probs,
                draft_token_ids=draft_token_ids,
                beta=self.beta,
                epsilon=self.epsilon,
                generator=generator
            )
        else:
            is_acc, cum_acc, num_acc = standard_verify_tokens_vectorized(
                target_probs=target_probs,
                draft_probs=draft_probs,
                draft_token_ids=draft_token_ids,
                epsilon=self.epsilon,
                generator=generator
            )
            tolerances = torch.zeros_like(draft_probs)

        accepted_this_round = num_acc.sum().item()
        self.total_accepted_tokens += accepted_this_round
        round_acc_rate = accepted_this_round / (B * K)
        self.history_acceptance_rates.append(round_acc_rate)

        return {
            "is_accepted": is_acc,
            "cum_accepted_mask": cum_acc,
            "num_accepted": num_acc,
            "tolerances": tolerances,
            "round_acceptance_rate": round_acc_rate,
            "cumulative_acceptance_rate": self.total_accepted_tokens / max(1, self.total_proposed_tokens)
        }

    def reset_telemetry(self):
        """Reset historical stats."""
        self.total_proposed_tokens = 0
        self.total_accepted_tokens = 0
        self.verification_rounds = 0
        self.history_acceptance_rates.clear()

