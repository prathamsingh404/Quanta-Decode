"""
Unit tests for Small-M CUDA-Core NVFP4 GEMV numerical correctness.
"""

import unittest
import torch
from quanta_decode.ops.quantization import quantize_to_nvfp4, dequantize_nvfp4
from quanta_decode.ops.gemv_cuda import nvfp4_gemv_small_m, NVFP4Linear


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestGEMVCorrectness(unittest.TestCase):
    def setUp(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(42)

    def test_gemv_small_m_batches(self):
        """Test M in [1, 2, 4, 8] with hidden dimensions."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")

        N, K = 128, 256
        W = torch.randn(N, K, device=self.device)
        W_packed, S_block, g_scale = quantize_to_nvfp4(W, block_size=16, global_scale=1.0)
        W_recon = dequantize_nvfp4(W_packed, S_block, global_scale=g_scale)

        for M in [1, 2, 4, 8]:
            X = torch.randn(M, K, device=self.device)
            # Reference: high-precision dequantized multiply
            Y_ref = torch.matmul(X, W_recon.t())

            # Quanta-Decode GEMV
            Y_quanta = nvfp4_gemv_small_m(W_packed, S_block, X, global_scale=g_scale)

            self.assertEqual(Y_quanta.shape, (M, N))
            cos_sim = torch.nn.functional.cosine_similarity(Y_ref.flatten(), Y_quanta.flatten(), dim=0).item()
            self.assertGreater(cos_sim, 0.999, f"M={M}: Cosine sim {cos_sim} too low vs reference")

    def test_nvfp4_linear_module(self):
        """Test drop-in NVFP4Linear module against torch.nn.Linear."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")

        in_f, out_f = 256, 128
        ref_linear = torch.nn.Linear(in_f, out_f, bias=True).to(self.device)
        quant_linear = NVFP4Linear.from_float(ref_linear)

        X = torch.randn(4, in_f, device=self.device)
        Y_ref = ref_linear(X)
        Y_quant = quant_linear(X)

        self.assertEqual(Y_quant.shape, Y_ref.shape)
        cos_sim = torch.nn.functional.cosine_similarity(Y_ref.flatten(), Y_quant.flatten(), dim=0).item()
        self.assertGreater(cos_sim, 0.985)


if __name__ == "__main__":
    unittest.main()

