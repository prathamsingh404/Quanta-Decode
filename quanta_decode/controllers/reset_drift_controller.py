"""
Quanta-Decode: Step-Aware ReSET Drift Controller.

Maintains constant-time scalar temperature scaling tailored for 4-bit inference.
Tracks rolling deliberation-step entropy and resets at structural boundaries
(newlines, reasoning tokens) to prevent cumulative NVFP4 quantization drift.
"""

from typing import Set, Optional, List, Dict, Any
import math
import torch
from quanta_decode.controllers.entropy_tracker import DeliberationEntropyTracker


class ReSETDriftController:
    """
    Reasoning-Step Entropy Tracking (ReSET) Drift Controller.

    Modulates temperature at macro-step boundaries rather than per-token,
    preventing continuous accumulation of FP4 rounding errors across long reasoning chains.
    """
    def __init__(
        self,
        base_temperature: float = 0.7,
        target_step_entropy: float = 1.20,
        entropy_std: float = 0.35,
        damping_gamma: float = 0.25,
        min_temperature: float = 0.2,
        max_temperature: float = 1.2,
        boundary_token_ids: Optional[Set[int]] = None,
        boundary_strings: Optional[List[str]] = None
    ):
        self.base_temperature = base_temperature
        self.current_temperature = base_temperature
        self.target_step_entropy = target_step_entropy
        self.entropy_std = max(1e-4, entropy_std)
        self.damping_gamma = damping_gamma
        self.min_temperature = min_temperature
        self.max_temperature = max_temperature

        # Boundary triggers
        self.boundary_token_ids = boundary_token_ids or set()
        self.boundary_strings = boundary_strings or [
            "\n", "\n\n", "</think>", "<think>", "Step ", "## ", "Therefore", "\\boxed{"
        ]

        self.tracker = DeliberationEntropyTracker()
        self.step_count = 0
        self.total_tokens = 0
        self.temperature_log: List[float] = [base_temperature]

    def register_boundary_token_ids(self, token_ids: Set[int]):
        """Register specific tokenizer IDs as structural step boundaries."""
        self.boundary_token_ids.update(token_ids)

    def is_boundary(self, token_id: Optional[int] = None, token_str: Optional[str] = None) -> bool:
        """Check if current token triggers a macro-step structural boundary."""
        if token_id is not None and token_id in self.boundary_token_ids:
            return True
        if token_str is not None:
            for s in self.boundary_strings:
                if s in token_str:
                    return True
        return False

    def step(
        self,
        probs: torch.Tensor,
        token_id: Optional[int] = None,
        token_str: Optional[str] = None
    ) -> float:
        """
        Record a generated token, update entropy, and check for macro-step reset.

        Args:
            probs: Target model output probability distribution [vocab_size]
            token_id: The sampled token ID
            token_str: Decoded string representation of token

        Returns:
            Current active temperature for next sampling step.
        """
        self.total_tokens += 1
        entropy = self.tracker.update(probs)

        # Check for structural boundary
        if self.is_boundary(token_id=token_id, token_str=token_str):
            step_mean_entropy = self.tracker.reset_step()
            self.step_count += 1

            # Compute macro-step scalar adjustment
            # Delta positive => entropy higher than target => cool down (reduce T)
            # Delta negative => entropy lower than target => warm up (increase T)
            delta = (step_mean_entropy - self.target_step_entropy) / self.entropy_std
            scale_factor = math.exp(-self.damping_gamma * delta)

            new_temp = self.base_temperature * scale_factor
            self.current_temperature = max(
                self.min_temperature,
                min(self.max_temperature, new_temp)
            )
            self.temperature_log.append(self.current_temperature)

        return self.current_temperature

    def get_summary_metrics(self) -> Dict[str, Any]:
        """Return diagnostic metrics of trajectory drift control."""
        return {
            "total_tokens": self.total_tokens,
            "total_macro_steps": self.step_count,
            "base_temperature": self.base_temperature,
            "current_temperature": self.current_temperature,
            "temperature_min": min(self.temperature_log),
            "temperature_max": max(self.temperature_log),
            "step_entropies": self.tracker.history_step_entropies
        }

