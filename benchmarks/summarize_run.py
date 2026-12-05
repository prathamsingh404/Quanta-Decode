"""Compare a completed Windows run with the measurable criteria in the project brief."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--quality", action="store_true")
    parser.add_argument("--qwen-quality", action="store_true")
    args = parser.parse_args()
    root = args.artifacts

    def read(name):
        return json.loads((root / name).read_text(encoding="utf-8"))

    checkpoint = read("checkpoint_1_report.json")
    gemv = read("large_projection_bandwidth.json")
    verifier = read("verifier_latency.json")
    greedy = read("greedy_and_http.json")
    serving = read("serving_ablation.json")
    routing = read("draft_routing.json")
    native = read("native_w4a4_parity.json")
    adaptive = read("adaptive_fp4_parity.json")
    bandwidth = next(row["fraction_of_copy_bandwidth"] for row in gemv["rows"] if row["m"] == 4)
    high_temp = []
    for temperature in (.8, 1.):
        rates = {row["mode"]: row["tokens_per_second"] for row in serving["summary"]
                 if row["precision"] == "nvfp4_bfloat16" and row["temperature"] == temperature}
        gain = rates["coupled"] / rates["exact"] - 1
        high_temp.append(dict(temperature=temperature, coupled_over_exact_gain=gain,
                              reaches_15_percent=gain >= .15))
    result = dict(gpu=gemv["gpu"], format_checkpoint=checkpoint["status"],
                  format_checkpoint_policy=checkpoint["scale_policy"],
                  original_absmax_gaussian_sqnr_db=checkpoint["absmax_reference"]["gaussian"]["sqnr_db"],
                  original_absmax_reaches_sqnr_target=checkpoint["absmax_reference"]["gaussian"]["sqnr_db"] > 21,
                  greedy_token_agreement=greedy["aligned_agreement"],
                  greedy_sample_complete=greedy["finished"], zero_budget_identical=greedy["zero_budget_identical"],
                  native_greedy_identical=native["greedy_identical"],
                  adaptive_precision_greedy_identical=adaptive["greedy_identical"],
                  routing_greedy_identical=routing["greedy_identical"], routing_throughput=routing["summary"],
                  m4_fraction_of_measured_copy=bandwidth, reaches_70_percent_of_copy=bandwidth >= .7,
                  verifier_speedup=verifier["latency_speedup"],
                  verifier_scratch_reduction=verifier["scratch_reduction_fraction"],
                  reaches_verifier_targets=verifier["latency_speedup"] >= 2.5 and verifier["scratch_reduction_fraction"] >= .6,
                  high_temperature=high_temp,
                  reaches_15_percent_in_both_conditions=all(row["reaches_15_percent"] for row in high_temp),
                  unverified=["vLLM-CUTLASS comparison", "B200 and pre-Blackwell hardware",
                              "AIME-120 and MATH-500 accuracy", "full GSM8K accuracy preservation"])
    if args.quality:
        result["gsm8k_subset"] = read("instruction_model_accuracy.json")["summary"] + read("native_instruction_accuracy.json")["summary"]
        result["reference_likelihood"] = read("reference_answer_likelihood.json")["summary"]
    if args.qwen_quality:
        result["qwen_greedy_subset"] = read("qwen_greedy_accuracy.json")["summary"]
        result["qwen_stochastic_subset"] = read("qwen_budget_accuracy.json")["summary"]
    output = json.dumps(result, indent=2) + "\n"
    (root / "run_summary.json").write_text(output, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
