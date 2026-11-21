"""Unit coverage for the standalone mask adapter."""
import torch
import unittest
from quanta_decode.speculative.vllm_adapter import VLLMEARSSpeculativeVerifier


class TestAdapter(unittest.TestCase):
    def test_mask_shapes(self):
        """Check the adapter output dimensions on input probability tensors."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        verifier = VLLMEARSSpeculativeVerifier(beta=0.10, base_temperature=0.7)

        B, K, V = 2, 4, 100
        target_probs = torch.softmax(torch.randn(B, K, V, device=device), dim=-1)
        draft_ids = torch.randint(0, V, (B, K), device=device)
        draft_probs = torch.full((B, K), 0.25, device=device)

        cum_mask, num_acc, is_acc = verifier.verify_tokens(
            target_probs, draft_probs, draft_ids
        )

        self.assertEqual(cum_mask.shape, (B, K))
        self.assertEqual(num_acc.shape, (B,))
        self.assertEqual(is_acc.shape, (B, K))


if __name__ == "__main__":
    unittest.main()

