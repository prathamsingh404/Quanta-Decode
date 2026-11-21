"""
Quanta-Decode: Constant-Time Rolling Deliberation-Step Entropy Tracker.

Computes vocabulary entropy and maintains
running statistics across reasoning deliberation phases.
"""

from typing import Optional, List
import math
import torch


class DeliberationEntropyTracker:
    """
    Vocabulary reduction with constant-size running step statistics and a step history.
    """
    def __init__(self, vocab_size: int = 152064, ema_alpha: float = 0.15):
        self.vocab_size = vocab_size
        self.ema_alpha = ema_alpha

        # Running step statistics
        self.step_token_count = 0
        self.step_entropy_sum = 0.0
        self.step_entropy_sq_sum = 0.0
        self.step_ema_entropy = 0.0

        # Global trajectory history
        self.history_step_entropies: List[float] = []

    def update(self, probs: torch.Tensor) -> float:
        """
        Update rolling entropy with the current token's probability distribution.

        Args:
            probs: Probability distribution over vocabulary [vocab_size] or [1, vocab_size]

        Returns:
            Current token Shannon entropy (in nats)
        """
        if probs.ndim not in (1, 2) or (probs.ndim == 2 and probs.shape[0] != 1):
            raise ValueError("expected one token distribution per update")
        p = probs.reshape(-1).float()
        entropy = -torch.special.xlogy(p, p).sum().item()

        self.step_token_count += 1
        self.step_entropy_sum += entropy
        self.step_entropy_sq_sum += (entropy * entropy)

        if self.step_token_count == 1:
            self.step_ema_entropy = entropy
        else:
            self.step_ema_entropy = (
                self.ema_alpha * entropy + (1.0 - self.ema_alpha) * self.step_ema_entropy
            )

        return entropy

    @property
    def mean_step_entropy(self) -> float:
        """Average entropy of the current deliberation step."""
        if self.step_token_count == 0:
            return 0.0
        return self.step_entropy_sum / self.step_token_count

    @property
    def var_step_entropy(self) -> float:
        """Variance of entropy within the current deliberation step."""
        if self.step_token_count <= 1:
            return 0.0
        mean = self.mean_step_entropy
        variance = (self.step_entropy_sq_sum / self.step_token_count) - (mean * mean)
        return max(0.0, variance)

    def reset_step(self) -> float:
        """
        Reset at structural step boundary and archive the step mean.
        Constant-time O(1) operation.
        """
        step_mean = self.mean_step_entropy
        self.history_step_entropies.append(step_mean)

        self.step_token_count = 0
        self.step_entropy_sum = 0.0
        self.step_entropy_sq_sum = 0.0
        self.step_ema_entropy = 0.0

        return step_mean

