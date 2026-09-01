"""
Quanta-Decode: Efficient Adaptive Rejection Sampling (EARS) Kernel.

Implements the dynamic confidence-modulated acceptance criteria:
    P_target / P_draft >= U - beta * (1 - max(P_target))

Where:
    - (1 - max(P_target)) tracks predictive step uncertainty.
    - beta is the tolerance scaling factor (typically 0.10).
    - Prevents high-temperature rejection collapse in speculative decoding.
"""

from typing import Tuple, Optional, Dict, Any
import torch
import torch.nn.functional as F


def ears_verify_tokens_vectorized(
    target_probs: torch.Tensor,
    draft_probs: torch.Tensor,
    draft_token_ids: torch.Tensor,
    beta: float = 0.10,
    epsilon: float = 1e-10,
    generator: Optional[torch.Generator] = None
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Fused Vectorized GPU Speculative Verification with EARS.

    Args:
        target_probs: Target model probabilities [batch_size, draft_len, vocab_size]
        draft_probs: Draft token probabilities [batch_size, draft_len]
        draft_token_ids: Proposed draft token IDs [batch_size, draft_len]
        beta: Tolerance scale hyperparameter (default: 0.10)
        epsilon: Stability epsilon to prevent division by zero
        generator: Optional PyTorch random generator for reproducibility

    Returns:
        is_accepted: Boolean mask [batch_size, draft_len] of individual token acceptance
        cum_accepted: Boolean mask [batch_size, draft_len] accounting for sequential dependency
        num_accepted: Tensor [batch_size] count of accepted tokens per sequence
        tolerances: Tensor [batch_size, draft_len] step uncertainty tolerances
    """
    assert target_probs.dim() == 3, f"Expected [B, K, V], got {target_probs.shape}"
    assert draft_probs.dim() == 2, f"Expected [B, K], got {draft_probs.shape}"
    assert draft_token_ids.dim() == 2, f"Expected [B, K], got {draft_token_ids.shape}"

    B, K, V = target_probs.shape

    # 1. Target model maximum probability across vocab at each step
    max_target_probs, _ = torch.max(target_probs, dim=-1) # [B, K]

    # 2. Extract probability assigned by target model to the draft tokens
    p_target = target_probs.gather(dim=-1, index=draft_token_ids.unsqueeze(-1)).squeeze(-1) # [B, K]
    p_draft = torch.clamp(draft_probs, min=epsilon) # [B, K]

    # 3. Compute ratio and adaptive tolerance
    ratio = p_target / p_draft
    uncertainty = 1.0 - max_target_probs
    tolerances = beta * uncertainty # [B, K]

    # 4. Draw uniform random noise U ~ Uniform(0, 1)
    uniform_rand = torch.rand(
        ratio.shape,
        dtype=ratio.dtype,
        device=ratio.device,
        generator=generator
    )

    # 5. EARS dynamic acceptance condition:
    # Accept if: ratio >= U - tolerance
    # Clamped to >= 0 so threshold cannot be negative
    adjusted_threshold = torch.clamp(uniform_rand - tolerances, min=0.0)
    is_accepted = ratio >= adjusted_threshold # [B, K]

    # 6. Sequential prefix condition:
    # A draft token k is valid only if ALL previous tokens 0..k-1 were accepted
    cum_accepted_mask = torch.cumprod(is_accepted.long(), dim=-1).bool() # [B, K]
    num_accepted = torch.sum(cum_accepted_mask.long(), dim=-1) # [B]

    return is_accepted, cum_accepted_mask, num_accepted, tolerances


def standard_verify_tokens_vectorized(
    target_probs: torch.Tensor,
    draft_probs: torch.Tensor,
    draft_token_ids: torch.Tensor,
    epsilon: float = 1e-10,
    generator: Optional[torch.Generator] = None
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Baseline Standard Rejection Sampling:
        P_target / P_draft >= U
    """
    max_target_probs, _ = torch.max(target_probs, dim=-1)
    p_target = target_probs.gather(dim=-1, index=draft_token_ids.unsqueeze(-1)).squeeze(-1)
    p_draft = torch.clamp(draft_probs, min=epsilon)

    ratio = p_target / p_draft
    uniform_rand = torch.rand(
        ratio.shape,
        dtype=ratio.dtype,
        device=ratio.device,
        generator=generator
    )

    is_accepted = ratio >= uniform_rand
    cum_accepted_mask = torch.cumprod(is_accepted.long(), dim=-1).bool()
    num_accepted = torch.sum(cum_accepted_mask.long(), dim=-1)

    return is_accepted, cum_accepted_mask, num_accepted

