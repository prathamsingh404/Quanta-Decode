"""Render only measurements present in the Windows benchmark reports."""
import argparse
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--verification-study", action="store_true", help="plot suffix interventions and serving ratios")
    args = parser.parse_args()
    root = args.artifacts
    out = root / "plots"
    out.mkdir(parents=True, exist_ok=True)
    def read(name):
        return json.loads((root / name).read_text(encoding="utf-8"))
    def save(fig, name):
        fig.savefig(out / name, dpi=180, bbox_inches="tight")
        plt.close(fig)
    if args.verification_study:
        leakage = read("future_token_scale_replay.json")
        serving_report = read("distilled_objective_comparison.json")
        serving = serving_report["summary"]
        prompt_count = len({r["source_row"] for r in serving_report["runs"]})
        fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
        for run in leakage["runs"]:
            if run["precision"] == "native_w4a4":
                rows = [r for r in run["cases"] if "tv" in r]
                label = {"gpt_neo": "GPT-Neo", "llama": "SmolLM2"}.get(run["architecture"], run["architecture"])
                a.scatter([r["source_row"] for r in rows], [r["tv"] for r in rows], s=22, label=label)
                a.plot([r["source_row"] for r in rows], [r["fixed_scale"]["tv"] for r in rows],
                       color="black", linewidth=1)
        a.plot([], [], color="black", linewidth=1, label="Original scales held fixed")
        a.set(title=f"Effect of changing {leakage['future']} future tokens", xlabel="GSM8K test row",
              ylabel="Earlier prediction change (TV distance)")
        fig.legend(*a.get_legend_handles_labels(), loc="outside lower left", ncols=3, fontsize=8)
        routes = [("base", "Original draft"), ("trained", "KL draft"), ("alternative", "TV draft"),
                  ("direct", "FP4 direct"), ("dense_direct", "FP16 direct")]
        for i, (route, label) in enumerate(routes):
            row = serving[route]
            ratio = row["ratio_to_direct"]
            lo, hi = row["paired_prompt_bootstrap_95"]
            b.hlines(i, lo, hi, color="#335e80", linewidth=2)
            b.scatter(ratio, i, s=36, color="#335e80")
        b.set_yticks(range(len(routes)), [label for _, label in routes])
        b.axvline(1, color="gray", linestyle="--", linewidth=1)
        b.set(title=f"Throughput on {prompt_count} separate questions", xlabel="Tokens/s relative to rowwise FP4 direct",
              xlim=(0, max(r["paired_prompt_bootstrap_95"][1] for r in serving.values()) * 1.05))
        b.invert_yaxis()
        fig.suptitle(f"{leakage['gpu']} · Native FP4 verification", fontsize=14)
        save(fig, "fp4_verification_study.png")
        return
    projections = read("projection_crossover.json")
    rows = projections["rows"]
    fig, ax = plt.subplots(layout="constrained")
    for name, label in (("cuda_core","CUDA-core W4A16"), ("tensor_core_w4a16","Tensor-core W4A16"),
                        ("dense_fp16","Dense FP16"), ("adaptive","Measured dispatch"),
                        ("native_w4a4_dynamic","Native W4A4, including activation packing"),
                        ("native_w4a4_prepacked","Native W4A4, prepacked inputs")):
        data = [r for r in rows if name in r["median_us"]]
        if data:
            ax.plot([r["m"] for r in data], [r["median_us"][name] for r in data], marker="o", label=label)
    ax.set(xscale="log", yscale="log", xlabel="Activation rows", ylabel="Median latency (µs)",
           title=f"Projection latency · {projections['shape'][0]} × {projections['shape'][1]}")
    ax.set_xticks([r["m"] for r in rows], [str(r["m"]) for r in rows])
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=2, fontsize=8)
    save(fig, "gemv_crossover.png")
    serving = read("serving_ablation.json")
    fig, (a,b) = plt.subplots(1,2,figsize=(9,4),layout="constrained")
    for precision, mode in sorted({(r["precision"],r["mode"]) for r in serving["summary"]}):
        group = sorted((r for r in serving["summary"] if (r["precision"],r["mode"]) == (precision,mode)),
                       key=lambda r:r["temperature"])
        label = {"dense_bfloat16":"BF16", "nvfp4_bfloat16":"W4A16"}.get(precision, precision) + " " + mode.replace("_", " ")
        temps = [r["temperature"] for r in group]
        line, = a.plot(temps,[r["tokens_per_second"] for r in group],marker="o",label=label)
        with_drafts = [r for r in group if r["proposed"]]
        if with_drafts:
            b.plot([r["temperature"] for r in with_drafts],
                   [100*r["accepted"]/r["proposed"] for r in with_drafts],marker="o",color=line.get_color(),label=label)
    a.set(xlabel="Temperature",ylabel="Generated tokens/s")
    b.set(xlabel="Temperature",ylabel="Accepted draft tokens (%)")
    fig.legend(*a.get_legend_handles_labels(), loc="outside lower center", ncols=3,fontsize=8)
    fig.suptitle(f"Standalone generation · {serving['questions']} GSM8K questions")
    save(fig, "speculative_throughput.png")
    sample = [r for r in serving["summary"] if r["temperature"] == max(x["temperature"] for x in serving["summary"])]
    caption = f"{serving['questions']} questions, {serving['max_new_tokens']}-token cap"
    latency_label = "Median warm request time (seconds)"
    if (root / "instruction_model_accuracy.json").exists():
        instruction = read("instruction_model_accuracy.json")
        evaluations = [instruction]
        if (root / "native_instruction_accuracy.json").exists():
            evaluations.append(read("native_instruction_accuracy.json"))
        sample = []
        for evaluation in evaluations:
            for row in evaluation["summary"]:
                group = [r for r in evaluation["runs"] if (r["precision"],r["mode"]) == (row["precision"],row["mode"])]
                sample.append(dict(row, median_request_seconds=median(r["seconds"] for r in group)))
        caption = f"{instruction['questions']} GSM8K questions, {instruction['max_new_tokens']}-token cap"
        latency_label = "Median request seconds (includes cold calls)"
    fig,(a,b) = plt.subplots(1,2,figsize=(9,4.3),sharey=True,layout="constrained")
    names = {"dense":"BF16", "nvfp4":"W4A16", "native_w4a4":"W4A4"}
    labels = [names.get(r["precision"].replace("_bfloat16", ""), r["precision"])+" "+r["mode"].replace("_"," ")
              for r in sample]
    a.barh(labels,[r["median_request_seconds"] for r in sample],color="#39699a")
    b.scatter([100*r["correct"]/r["questions"] for r in sample],labels,color="#aa5425")
    a.set(xlabel=latency_label)
    b.set(xlabel="Exact final answers (%)",xlim=(-4,104))
    fig.suptitle(f"Observed accuracy and latency · {caption}")
    save(fig,"reasoning_accuracy_latency.png")
    bw = read("large_projection_bandwidth.json")
    fig,ax = plt.subplots(layout="constrained")
    ax.bar([str(r["m"]) for r in bw["rows"]],[r["effective_gb_s"] for r in bw["rows"]],color="#39699a")
    ax.axhline(bw["copy_read_write_gb_s"],color="#aa5425",ls="--",label="Measured device copy (read + write)")
    ax.set(xlabel="Activation rows",ylabel="GB/s",title=f"Effective packed GEMV bandwidth · {bw['shape'][0]} × {bw['shape'][1]}")
    ax.legend(fontsize=8)
    save(fig,"effective_bandwidth.png")


if __name__ == "__main__":
    main()
