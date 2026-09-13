"""
End-to-End Integration Test for Project Quanta-Decode.
"""

import unittest
import torch
from quanta_decode.ops.gemv_cuda import NVFP4Linear
from quanta_decode.speculative.speculative_engine import SpeculativeDecodingEngine
from quanta_decode.controllers.reset_drift_controller import ReSETDriftController
from quanta_decode.speculative.vllm_adapter import VLLMEARSSpeculativeVerifier


class TestEndToEndPipeline(unittest.TestCase):
    def test_end_to_end_speculative_simulation(self):
        """Simulate 30 speculative decoding steps on GPU."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        engine = SpeculativeDecodingEngine(
            vocab_size=1000,
            draft_length=4,
            beta=0.10,
            enable_ears=True,
            enable_reset=True,
            base_temperature=0.8,
            device=device
        )

        metrics = engine.run_generation(
            num_target_steps=30,
            batch_size=1,
            temperature=0.8,
            agreement_factor=0.85
        )

        self.assertGreater(metrics["total_emitted_tokens"], 30)
        self.assertGreater(metrics["acceptance_rate"], 0.20)
        self.assertGreater(metrics["speculative_speedup"], 1.0)
        self.assertGreater(metrics["tokens_per_second"], 0.0)

    def test_vllm_adapter_interface(self):
        """Verify compatibility with vLLM verifier interface."""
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

