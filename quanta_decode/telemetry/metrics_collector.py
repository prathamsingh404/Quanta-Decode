"""
Quanta-Decode: Telemetry & Roofline Model Collector.

Quantifies arithmetic intensity, memory traffic, and latency gains across
small-M decode verification workloads on NVIDIA Blackwell (B200 / SM100).
"""

from typing import Dict, Any, List


class RooflineModelCollector:
    """
    Theoretical and measured Roofline model for Small-M GEMV vs Tensor Core GEMM.
    """
    def __init__(
        self,
        dram_bandwidth_tb_s: float = 8.0,      # Blackwell B200 HBM3e: 8.0 TB/s
        cuda_core_tflops: float = 90.0,         # Blackwell CUDA Core FP16/FP32: ~90 TFLOPS
        tensor_core_tflops: float = 4500.0      # Blackwell FP4 Tensor Core: 4500 TFLOPS
    ):
        self.dram_bandwidth_gb_s = dram_bandwidth_tb_s * 1000.0
        self.cuda_core_gflops = cuda_core_tflops * 1000.0
        self.tensor_core_gflops = tensor_core_tflops * 1000.0

    def compute_gemv_traffic(
        self,
        M: int,
        N: int,
        K: int
    ) -> Dict[str, float]:
        """
        Compute memory traffic (in bytes) and FLOPs for M x N x K GEMV.

        For NVFP4:
        - Packed weights: N * (K / 2) bytes
        - Group-16 scales: N * (K / 16) bytes
        - Total weight memory = N * K * (0.5 + 0.0625) = N * K * 0.5625 bytes
        - Activation X: M * K * 2 bytes (FP16/BF16)
        - Output Y: M * N * 2 bytes (FP16/BF16)
        - Compute: 2 * M * N * K FLOPs
        """
        weight_bytes = N * (K * 0.5)
        scale_bytes = N * (K / 16.0)
        nvfp4_model_bytes = weight_bytes + scale_bytes

        act_bytes = M * K * 2.0
        out_bytes = M * N * 2.0
        total_quanta_bytes = nvfp4_model_bytes + act_bytes + out_bytes

        # Baseline SGLang memory traffic: includes intermediate FP8 workspace buffer [N, K] bytes
        sglang_intermediate_buffer_bytes = N * K * 1.0
        total_sglang_bytes = total_quanta_bytes + sglang_intermediate_buffer_bytes

        total_flops = 2.0 * M * N * K
        operational_intensity = total_flops / total_quanta_bytes

        # Theoretical minimum memory bound latency (microseconds)
        min_quanta_latency_us = (total_quanta_bytes / (self.dram_bandwidth_gb_s * 1e9)) * 1e6
        min_sglang_latency_us = (total_sglang_bytes / (self.dram_bandwidth_gb_s * 1e9)) * 1e6

        return {
            "M": M,
            "N": N,
            "K": K,
            "total_flops": total_flops,
            "quanta_memory_bytes": total_quanta_bytes,
            "sglang_memory_bytes": total_sglang_bytes,
            "operational_intensity_flop_per_byte": operational_intensity,
            "theoretical_min_latency_quanta_us": min_quanta_latency_us,
            "theoretical_min_latency_sglang_us": min_sglang_latency_us,
            "bandwidth_reduction_factor": total_sglang_bytes / total_quanta_bytes
        }

    def format_roofline_summary(self, M_values: List[int], N: int = 8192, K: int = 8192) -> str:
        """Format a markdown table summarizing traffic and latency."""
        lines = [
            f"### Roofline Telemetry Analysis (N={N}, K={K}, Blackwell B200 8.0 TB/s)",
            "",
            "| Batch (M) | Total FLOPs | Quanta Traffic (MB) | SGLang Traffic (MB) | Traffic Reduction | Min Latency Quanta (µs) | Min Latency Baseline (µs) |",
            "|:---:|:---:|:---:|:---:|:---:|:---:|:---:|"
        ]

        for m in M_values:
            stat = self.compute_gemv_traffic(m, N, K)
            q_mb = stat["quanta_memory_bytes"] / (1024 * 1024)
            s_mb = stat["sglang_memory_bytes"] / (1024 * 1024)
            reduc = stat["bandwidth_reduction_factor"]
            q_us = stat["theoretical_min_latency_quanta_us"]
            s_us = stat["theoretical_min_latency_sglang_us"]
            lines.append(
                f"| {m} | {stat['total_flops']/(1e9):.2f} GFLOP | {q_mb:.2f} MB | {s_mb:.2f} MB | **{reduc:.2f}x** | **{q_us:.2f} µs** | {s_us:.2f} µs |"
            )

        return "\n".join(lines)

