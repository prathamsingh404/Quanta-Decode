"""Test train-only fixed activation scales on untouched instruction-model answers."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import median

import torch

from benchmarks.bench_future_tokens import record_scales, replay_scales
from benchmarks.bench_reference_answers import score_answer
from quanta_decode.generate import load_decoder


def paired_nll(rows, baseline, seed=109):
    """Resample questions jointly and retain the token weighting of corpus perplexity."""
    reference = {r["source_row"]: r for r in baseline}
    differences = [(r["nll"]-reference[r["source_row"]]["nll"], r["answer_tokens"]) for r in rows]
    def mean(sample):
        return sum(loss for loss, _ in sample)/sum(n for _, n in sample)
    rng = random.Random(seed)
    samples = sorted(mean(rng.choices(differences, k=len(rows))) for _ in range(2000))
    return dict(mean_delta_nats=mean(differences), paired_prompt_bootstrap_95=[samples[49], samples[1949]])


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("target", "train-data", "test-data", "output"):
        p.add_argument("--"+arg, required=True, type=Path)
    p.add_argument("--calibration-count", type=int, default=32)
    p.add_argument("--offset", type=int, default=200)
    p.add_argument("--limit", type=int, default=8)
    args = p.parse_args()
    train, test = [path.read_bytes() for path in (args.train_data, args.test_data)]
    calibration = [json.loads(row)["question"] for row in train.splitlines() if row.strip()][:args.calibration_count]
    cases = [json.loads(row) for row in test.splitlines() if row.strip()][args.offset:args.offset+args.limit]
    if (min(args.calibration_count, args.limit) < 1 or args.offset < 0 or len(cases) != args.limit
            or len(calibration) != args.calibration_count or train == test):
        p.error("use distinct calibration and test files with sufficient rows")
    if {q.strip() for q in calibration} & {c["question"].strip() for c in cases}:
        p.error("the calibration and evaluation prompts overlap")
    result = dict(target=args.target.name, torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                  dtype="bfloat16", train_sha256=hashlib.sha256(train).hexdigest(),
                  test_sha256=hashlib.sha256(test).hexdigest(), calibration_rows=list(range(len(calibration))),
                  test_offset=args.offset, cases=[], summary={})
    for route in ("dense", "native_w4a4", "rowwise_w4a4", "fixed_calibrated"):
        precision = "native_w4a4" if route == "fixed_calibrated" else route
        engine, names = load_decoder(args.target, precision=precision, dtype=torch.bfloat16)
        def prompt_ids(text):
            ids = engine.tokenizer.apply_chat_template([{"role":"user", "content":text}],
                                                      add_generation_prompt=True, tokenize=True)
            return torch.tensor([ids], device=engine.device)

        intervention = nullcontext()
        if route == "fixed_calibrated":
            observations = {name: [] for name in names}
            for question in calibration:
                scales = {}
                with record_scales(engine.target, names, scales):
                    engine.target(prompt_ids(question), use_cache=False)
                for name in names:
                    observations[name].append(scales[engine.target.get_submodule(name)].item())
            result["fixed_scales"] = {name: median(values) for name, values in observations.items()}
            fixed = {engine.target.get_submodule(name): torch.tensor(g, device=engine.device, dtype=torch.float32)
                     for name,g in result["fixed_scales"].items()}
            intervention = replay_scales(engine.target, names, fixed)
        rows = []
        with intervention:
            for i, case in enumerate(cases, args.offset):
                prefix = prompt_ids(case["question"])
                answer = engine.tokenizer.encode(case["answer"], return_tensors="pt", add_special_tokens=False)
                if not answer.numel():
                    raise ValueError(f"empty reference answer on row {i}")
                ids = torch.cat((prefix, answer.to(engine.device)), dim=1)
                top, nll = score_answer(engine.target, ids, prefix.size(1), engine.vocab, full_prefill=True)
                rows.append(dict(source_row=i, route=route, answer_tokens=answer.numel(), nll=nll,
                                 reference_top1_matches=(top == ids[0, prefix.size(1):]).sum().item()))
        count = sum(r["answer_tokens"] for r in rows)
        loss = sum(r["nll"] for r in rows)/count
        result["cases"].extend(rows)
        result["summary"][route] = dict(answer_tokens=count, mean_nll=loss, perplexity=math.exp(loss),
                                       reference_top1=sum(r["reference_top1_matches"] for r in rows)/count)
        if route != "dense":
            result["summary"][route]["against_dense"] = paired_nll(rows, [r for r in result["cases"] if r["route"]=="dense"])
        if route == "fixed_calibrated":
            result["summary"][route]["against_rowwise"] = paired_nll(rows, [r for r in result["cases"] if r["route"]=="rowwise_w4a4"])
        print(route, result["summary"][route], flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
        del engine


if __name__ == "__main__":
    main()
