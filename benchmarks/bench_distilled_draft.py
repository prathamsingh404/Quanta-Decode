"""Pair original and distilled speculation with quantized and dense direct decoding."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from quanta_decode.generate import load_decoder
from quanta_decode.speculative.coupled import Policy


def summarize(runs, reference, seed):
    # Resample complete prompts, keeping every route and repeat in each draw.
    prompts = sorted({r["source_row"] for r in runs})
    routes = sorted({r["route"] for r in runs})
    counts = {route: [] for route in routes}
    for route in routes:
        for prompt in prompts:
            group = [r for r in runs if r["route"] == route and r["source_row"] == prompt]
            counts[route].append((sum(len(r["token_ids"]) for r in group), sum(r["seconds"] for r in group)))

    def rate(route, indices):
        totals = [counts[route][i] for i in indices]
        return sum(row[0] for row in totals)/sum(row[1] for row in totals)

    rng = random.Random(seed)
    indices = range(len(prompts))
    draws = [rng.choices(indices, k=len(prompts)) for _ in range(2000)]
    summary = {}
    for route in routes:
        distribution = sorted(rate(route, sample)/rate(reference, sample) for sample in draws)
        steps = [step for r in runs if r["route"] == route for step in r["steps"]]
        summary[route] = dict(tokens_per_second=rate(route, indices),
                              ratio_to_direct=rate(route, indices)/rate(reference, indices),
                              paired_prompt_bootstrap_95=[distribution[49], distribution[1949]],
                              accepted=sum(s["accepted"] for s in steps), proposed=sum(s["proposed"] for s in steps),
                              rounds=len(steps), tokens=sum(s["emitted"] for s in steps))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("target", "draft", "trained", "dataset", "output"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--alternative", type=Path, help="optional second trained draft for a paired ablation")
    parser.add_argument("--offset", type=int, default=96)
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--tokens", type=int, default=24)
    parser.add_argument("--width", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=.8)
    parser.add_argument("--seed", type=int, default=419)
    args = parser.parse_args()
    if min(args.width, args.limit, args.tokens, args.repeats) < 1 or args.offset < 0:
        parser.error("use positive counts and a nonnegative dataset offset")
    policy = Policy(temperature=args.temperature)
    data = args.dataset.read_bytes()
    questions = [json.loads(row)["question"] for row in data.splitlines() if row.strip()]
    if args.offset + args.limit > len(questions):
        parser.error("requested range exceeds available prompts")
    engine, layers = load_decoder(args.target, args.draft, precision="rowwise_w4a4")
    dense, _ = load_decoder(args.target, precision="dense")
    assistants = {"base": engine.draft}
    checkpoints = {"trained": args.trained}
    if args.alternative:
        checkpoints["alternative"] = args.alternative
    for route, path in checkpoints.items():
        if AutoTokenizer.from_pretrained(path).get_vocab() != engine.tokenizer.get_vocab():
            parser.error(f"{route} checkpoint has incompatible vocabulary")
        assistants[route] = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16).eval().cuda()
    routes = ["direct", *assistants, "dense_direct"]

    def run(route, prompt, seed):
        model = dense if route == "dense_direct" else engine
        model.draft = assistants.get(route)
        return model.generate(prompt, args.tokens, args.width if model.draft is not None else 0, policy, seed)

    # Warm each route on a different source row from those in the timed set.
    if args.limit == len(questions):
        parser.error("leave one question outside the timed set for warmup")
    warm = questions[(args.offset+args.limit) % len(questions)]
    for route in routes:
        run(route, warm, args.seed)
    report = dict(target=args.target.name, draft=args.draft.name, trained=args.trained.name,
                  trained_weights={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in sorted(args.trained.glob("*.safetensors"))},
                  packed_layers=len(layers), dataset_sha256=hashlib.sha256(data).hexdigest(),
                  gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), dtype="float16",
                  width=args.width, max_new_tokens=args.tokens, temperature=args.temperature, runs=[])
    if args.alternative:
        report["alternative"] = args.alternative.name
        report["alternative_weights"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                         for p in sorted(args.alternative.glob("*.safetensors"))}
    for i in range(args.limit):
        source_row = args.offset + i
        for repeat in range(args.repeats):
            shift = (i + repeat) % len(routes)
            greedy_ids = []
            for route in routes[shift:] + routes[:shift]:
                result = run(route, questions[source_row], args.seed + i*args.repeats + repeat)
                result.update(route=route, source_row=source_row, repeat=repeat)
                report["runs"].append(result)
                if route != "dense_direct":
                    greedy_ids.append(result["token_ids"])
            if args.temperature == 0 and any(ids != greedy_ids[0] for ids in greedy_ids):
                raise RuntimeError(f"quantized greedy routes disagree on row {source_row}")
        print(f"finished {i+1}/{args.limit} prompts", flush=True)
    report["summary"] = summarize(report["runs"], "direct", args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
