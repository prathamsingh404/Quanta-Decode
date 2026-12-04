"""Reproduce the pinned Windows experiment from an installed project checkout."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from urllib.request import urlopen

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
TARGET = "21def0189f5705e2521767faed922f1f15e7d7db"
DRAFT = "77f1b168e219585646439073245fe87e56b3023e"
DATA_HASH = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, help="existing GPT-Neo-125M snapshot")
    parser.add_argument("--draft", type=Path, help="existing TinyStories-1M snapshot")
    parser.add_argument("--dataset", type=Path, help="original GSM8K test JSONL")
    parser.add_argument("--quality", action="store_true", help="also run both SmolLM2 instruction checkpoints")
    parser.add_argument("--instruction-target", type=Path)
    parser.add_argument("--instruction-draft", type=Path)
    parser.add_argument("--qwen-quality", action="store_true", help="also measure Qwen2.5-1.5B with its 0.5B draft")
    parser.add_argument("--qwen-target", type=Path)
    parser.add_argument("--qwen-draft", type=Path)
    parser.add_argument("--rowwise-study", action="store_true",
                        help="check rowwise native FP4 verification, paired latency, and held-out likelihood")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    target = args.target or Path(snapshot_download("EleutherAI/gpt-neo-125m", revision=TARGET,
                          allow_patterns=["model.safetensors", "*.json", "merges.txt"]))
    draft = args.draft or Path(snapshot_download("roneneldan/TinyStories-1M", revision=DRAFT,
                        allow_patterns=["pytorch_model.bin", "*.json", "merges.txt"]))
    dataset = args.dataset or (Path(os.getenv("LOCALAPPDATA", Path.home() / ".cache")) /
                               "quanta-decode" / "datasets" / "gsm8k-test.jsonl")
    if not dataset.exists() and args.dataset is None:
        url = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
        with urlopen(url, timeout=90) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != DATA_HASH:
            raise ValueError("downloaded GSM8K file differs from the recorded evaluation data")
        dataset.parent.mkdir(parents=True, exist_ok=True)
        dataset.write_bytes(data)
    if hashlib.sha256(dataset.read_bytes()).hexdigest() != DATA_HASH:
        raise ValueError("GSM8K file differs from the recorded evaluation data")
    models = ["--target", target.resolve(), "--draft", draft.resolve(), "--dataset", dataset.resolve()]
    weight = ["--weights", target.resolve() / "model.safetensors", "--tensor",
              "transformer.h.0.attn.attention.q_proj.weight"]

    def run(*cmd):
        subprocess.run([sys.executable, *map(str, cmd)], cwd=ROOT, check=True)

    run("-m", "pytest", "-q", "-ra", f"--junitxml={out / 'unit_tests.xml'}")
    run("scripts/checkpoint_1.py", *weight, "--tensor-glob", "transformer.h.*.attn.attention.q_proj.weight",
        "--extra-seeds", *range(8), "--output", out / "checkpoint_1_report.json")
    run("-m", "benchmarks.bench_kernel_crossover", *weight, "--output", out / "projection_crossover.json")
    run("-m", "benchmarks.bench_kernel_crossover", "--shape", 14336, 4096, "--m", 1, 4,
        "--output", out / "large_projection_bandwidth.json")
    run("scripts/verify_generation.py", *models, "--output", out / "greedy_and_http.json")
    run("-m", "benchmarks.bench_verifier", "--output", out / "verifier_latency.json")
    run("-m", "benchmarks.bench_speculative_e2e", *models, "--temperatures", 0, .4, .6, .8, 1,
        "--limit", 3, "--tokens", 32, "--output", out / "serving_ablation.json")
    run("-m", "benchmarks.bench_draft_routing", *models, "--output", out / "draft_routing.json")
    for precision in ("adaptive_fp4", "native_w4a4"):
        run("-m", "benchmarks.bench_draft_routing", *models, "--temperatures", 0, "--tokens", 24,
            "--limit", 2, "--repeat", 1, "--precision", precision, "--output", out / f"{precision}_parity.json")
    run("-m", "quanta_decode.generate", "--target", target.resolve(), "--draft", draft.resolve(),
        "--precision", "adaptive_fp4", "--temperature", 0, "--prompt", "A little bird sat on a branch",
        "--max-new-tokens", 16, "--output", out / "adaptive_generation.json")
    def instruction(repo, revision):
        return Path(snapshot_download(repo, revision=revision,
                    allow_patterns=["*.safetensors", "*.json", "merges.txt"]))

    if args.rowwise_study:
        run("scripts/verify_generation.py", *models, "--precision", "rowwise_w4a4", "--prompts", 1,
            "--stock-prompts", 1, "--tokens", 24, "--output", out / "rowwise_http.json")
        run("-m", "benchmarks.bench_prefix_invariance", "--target", target.resolve(), "--dataset", dataset.resolve(),
            "--output", out / "prefix_invariance.json")
        for precision in ("native_w4a4", "rowwise_w4a4"):
            run("-m", "benchmarks.bench_draft_routing", *models, "--precision", precision, "--offset", 5,
                "--limit", 2, "--tokens", 24, "--repeat", 1, "--output", out / f"heldout_{precision}.json")
        run("-m", "benchmarks.bench_draft_routing", *models, "--precision", "rowwise_w4a4", "--compare-serial",
            "--offset", 7, "--limit", 3, "--tokens", 32, "--repeat", 2, "--output", out / "rowwise_serial_comparison.json")
        reference = args.instruction_target or instruction("HuggingFaceTB/SmolLM2-360M-Instruct",
                                                          "a10cc1512eabd3dde888204e902eca88bddb4951")
        run("-m", "benchmarks.bench_reference_answers", "--target", reference.resolve(), "--dataset", dataset.resolve(),
            "--offset", 20, "--limit", 4, "--compare", "native_w4a4", "rowwise_w4a4",
            "--output", out / "rowwise_reference_likelihood.json")
    if args.quality:
        itarget = args.instruction_target or instruction("HuggingFaceTB/SmolLM2-360M-Instruct", "a10cc1512eabd3dde888204e902eca88bddb4951")
        idraft = args.instruction_draft or instruction("HuggingFaceTB/SmolLM2-135M-Instruct", "12fd25f77366fa6b3b4b768ec3050bf629380bac")
        args_shared = ["--target", itarget.resolve(), "--draft", idraft.resolve(), "--dataset", dataset.resolve()]
        for precisions, filename in ((["dense", "nvfp4"], "instruction_model_accuracy.json"),
                                     (["native_w4a4"], "native_instruction_accuracy.json")):
            run("-m", "benchmarks.bench_reasoning_accuracy", *args_shared, "--precisions", *precisions,
                "--output", out / filename)
        run("-m", "benchmarks.bench_reference_answers", "--target", itarget.resolve(), "--dataset", dataset.resolve(),
            "--output", out / "reference_answer_likelihood.json")
    if args.qwen_quality:
        qtarget = args.qwen_target or instruction("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306")
        qdraft = args.qwen_draft or instruction("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775")
        common = ["-m", "benchmarks.bench_reasoning_accuracy", "--target", qtarget.resolve(),
                  "--dataset", dataset.resolve(), "--tokens", 256]
        run(*common, "--temperature", 0, "--modes", "target_only", "--precisions", "dense", "nvfp4",
            "--output", out / "qwen_greedy_accuracy.json")
        run(*common, "--draft", qdraft.resolve(), "--temperature", .8, "--relaxation-budget", .05,
            "--modes", "reset", "coupled", "--precisions", "nvfp4", "--output", out / "qwen_budget_accuracy.json")
    run("-m", "benchmarks.plot_quanta_results", "--artifacts", out)
    flags = [flag for flag, enabled in (("--quality", args.quality), ("--qwen-quality", args.qwen_quality)) if enabled]
    run("-m", "benchmarks.summarize_run", "--artifacts", out, *flags)


if __name__ == "__main__":
    main()
