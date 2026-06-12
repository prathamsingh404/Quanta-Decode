"""
Unit tests for NVFP4 (E2M1) Bitwise Unpacking & Microscaling.
"""

import unittest
import torch
from quanta_decode.ops.quantization import (
    quantize_to_nvfp4,
    dequantize_nvfp4,
    quantize_scalar_e2m1,
    E2M1_VALUES,
    E2M1_MAGNITUDES
)


class TestNVFP4Bitwise(unittest.TestCase):
    def test_e2m1_exact_values(self):
        """Verify the 8 representable positive magnitudes."""
        expected = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
        for idx, val in enumerate(expected):
            self.assertAlmostEqual(E2M1_MAGNITUDES[idx].item(), val, places=5)

    def test_scalar_quantization_codes(self):
        """Verify scalar code mappings."""
        # Positive values
        self.assertEqual(quantize_scalar_e2m1(0.0), 0)
        self.assertEqual(quantize_scalar_e2m1(0.5), 1)
        self.assertEqual(quantize_scalar_e2m1(1.0), 2)
        self.assertEqual(quantize_scalar_e2m1(1.5), 3)
        self.assertEqual(quantize_scalar_e2m1(2.0), 4)
        self.assertEqual(quantize_scalar_e2m1(3.0), 5)
        self.assertEqual(quantize_scalar_e2m1(4.0), 6)
        self.assertEqual(quantize_scalar_e2m1(6.0), 7)

        # Negative values (sign bit = 8)
        self.assertEqual(quantize_scalar_e2m1(-0.5), 9)
        self.assertEqual(quantize_scalar_e2m1(-1.0), 10)
        self.assertEqual(quantize_scalar_e2m1(-6.0), 15)

    def test_group16_packing_roundtrip(self):
        """Test matrix packing and unpacking for block size 16."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        N, K = 32, 64 # 4 blocks of 16 along K
        torch.manual_seed(123)
        W = torch.randn(N, K, device=device)

        W_packed, S_block, g_scale = quantize_to_nvfp4(W, block_size=16, global_scale=1.5)

        self.assertEqual(W_packed.shape, (N, K // 2))
        self.assertEqual(S_block.shape, (N, K // 16))

        W_recon = dequantize_nvfp4(W_packed, S_block, global_scale=g_scale)
        self.assertEqual(W_recon.shape, (N, K))

        cos_sim = torch.nn.functional.cosine_similarity(W.flatten(), W_recon.flatten(), dim=0).item()
        self.assertGreater(cos_sim, 0.985, f"Cosine similarity {cos_sim} too low for NVFP4")


if __name__ == "__main__":
    unittest.main()

