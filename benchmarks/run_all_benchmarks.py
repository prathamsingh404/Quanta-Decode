"""
Quanta-Decode: Automated Master Benchmark Suite.

Executes all benchmarks (GEMV Latency, EARS Throughput, and ReSET Reasoning Drift)
and outputs a unified summary report.
"""

import os
import sys

# Ensure workspace root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from benchmarks.bench_gemv_latency import benchmark_gemv_latency
from benchmarks.bench_speculative_throughput import run_speculative_temperature_sweep
from benchmarks.bench_reasoning_drift import evaluate_reasoning_drift
from quanta_decode.telemetry.metrics_collector import RooflineModelCollector


def run_master_suite():
    print("=" * 80)
    print(" PROJECT QUANTA-DECODE: BENCHMARK EXECUTION SUITE")
    print(" Architecture: NVIDIA Blackwell B200 / SM100 / SM120")
    print("=" * 80)

    # 1. Theoretical Roofline Analysis
    collector = RooflineModelCollector()
    roofline_report = collector.format_roofline_summary([1, 2, 4, 8], N=8192, K=8192)
    print("\n" + roofline_report + "\n")

    # 2. GEMV Latency Benchmark
    print("\n>>> 1. BENCHMARKING SMALL-M CUDA-CORE NVFP4 GEMV LATENCY...")
    gemv_results = benchmark_gemv_latency(
        M_list=[1, 2, 4, 8],
        N_list=[4096, 8192],
        K_list=[4096, 8192],
        num_warmup=10,
        num_iters=30
    )

    # 3. Speculative Decoding Throughput Sweep
    print("\n>>> 2. BENCHMARKING SPECULATIVE DECODING THROUGHPUT (EARS)...")
    spec_results = run_speculative_temperature_sweep(
        temperatures=[0.0, 0.4, 0.6, 0.8, 1.0],
        num_rounds=40,
        draft_length=4
    )

    # 4. Long-Chain Reasoning Accuracy Drift (AIME/GPQA)
    print("\n>>> 3. BENCHMARKING REASONING DRIFT RETENTION (ReSET)...")
    drift_results = evaluate_reasoning_drift(
        num_macro_steps=40,
        tokens_per_step=35
    )

    print("\n" + "=" * 80)
    print(" ALL BENCHMARKS COMPLETED SUCCESSFULLY.")
    print("=" * 80)


if __name__ == "__main__":
    run_master_suite()
