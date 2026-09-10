"""
Unit tests for EARS (Efficient Adaptive Rejection Sampling).
"""

import unittest
import torch
import torch.nn.functional as F
from quanta_decode.ops.ears_triton import ears_verify_tokens_vectorized, standard_verify_tokens_vectorized
from quanta_decode.speculative.ears_sampler import EARSSpeculativeSampler


class TestEARSSampler(unittest.TestCase):
    def setUp(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(101)

    def test_tolerance_computation(self):
        """Verify dynamic tolerance = beta * (1 - max(P_t))."""
        B, K, V = 2, 4, 100
        # Case 1: Very confident target model (max prob = 0.95)
        confident_logits = torch.randn(B, K, V, device=self.device)
        confident_logits[:, :, 0] = 50.0 # Make class 0 dominant
        confident_probs = F.softmax(confident_logits, dim=-1)

        draft_ids = torch.zeros((B, K), dtype=torch.long, device=self.device)
        draft_probs = torch.full((B, K), 0.9, device=self.device)

        _, _, _, tols = ears_verify_tokens_vectorized(
            confident_probs, draft_probs, draft_ids, beta=0.10
        )
        # Tolerance should be very small (~ 0.10 * (1 - 0.999) ~ 0)
        self.assertLess(tols.max().item(), 0.01)

        # Case 2: Highly uncertain target model (uniform over 100 classes => max prob = 0.01)
        uncertain_logits = torch.zeros(B, K, V, device=self.device)
        uncertain_probs = F.softmax(uncertain_logits, dim=-1)

        _, _, _, uncert_tols = ears_verify_tokens_vectorized(
            uncertain_probs, draft_probs, draft_ids, beta=0.10
        )
        # Tolerance should be ~ 0.10 * (1 - 0.01) = 0.099
        self.assertAlmostEqual(uncert_tols.mean().item(), 0.099, places=2)

    def test_ears_acceptance_gain_under_uncertainty(self):
        """Verify EARS achieves higher acceptance rate than baseline under uncertainty."""
        B, K, V = 500, 4, 50
        # Flatter distributions simulating temperature = 0.8
        target_logits = torch.randn(B, K, V, device=self.device) * 0.5
        target_probs = F.softmax(target_logits, dim=-1)

        # Draft tokens with slight divergence
        draft_ids = torch.randint(0, V, (B, K), device=self.device)
        draft_probs = target_probs.gather(dim=-1, index=draft_ids.unsqueeze(-1)).squeeze(-1) * 1.15
        draft_probs = torch.clamp(draft_probs, min=0.01, max=0.99)

        # Run Standard Baseline
        gen = torch.Generator(device=self.device).manual_seed(42)
        _, _, num_std = standard_verify_tokens_vectorized(
            target_probs, draft_probs, draft_ids, generator=gen
        )

        # Run EARS
        gen = torch.Generator(device=self.device).manual_seed(42)
        _, _, num_ears, _ = ears_verify_tokens_vectorized(
            target_probs, draft_probs, draft_ids, beta=0.15, generator=gen
        )

        acc_std = num_std.float().mean().item()
        acc_ears = num_ears.float().mean().item()

        self.assertGreater(acc_ears, acc_std, "EARS must accept more tokens than rigid baseline under uncertainty")


if __name__ == "__main__":
    unittest.main()

