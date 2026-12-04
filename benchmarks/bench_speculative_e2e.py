"""Paired real-model decoding and exact final-answer evaluation on GSM8K JSONL."""
import argparse
import hashlib
import json
import re
import statistics
from decimal import Decimal
from pathlib import Path

import torch

from quanta_decode.generate import load_decoder, pack_projections
from quanta_decode.speculative.coupled import Policy


NUMBER = r"[-+]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"


def answer(text):
    matches = re.findall(rf"(?m)^[ \t]*####[ \t]*({NUMBER})[ \t]*\r?$", text)
    return Decimal(matches[-1].replace(",", "")) if matches else None


def explicit_final(text):
    """Secondary extraction for an explicitly labelled or boxed terminal number."""
    lines = text.strip().splitlines()
    if not lines:
        return None
    line = lines[-1].strip()
    match = re.fullmatch(rf"(?:final answer\s*:\s*\$?({NUMBER})\.?|"
                         rf"\\boxed\{{({NUMBER})\}}\.?)", line, re.IGNORECASE)
    if match:
        return Decimal(next(value for value in match.groups() if value is not None).replace(",", ""))
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", required=True)
    p.add_argument("--draft", required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--draft-length", type=int, default=4)
    p.add_argument("--temperatures", type=float, nargs="+", default=[0., .6, .8, 1.])
    p.add_argument("--beta", type=float, default=.1)
    p.add_argument("--reference-entropy", type=float, default=0.)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="bfloat16")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    data = args.dataset.read_bytes()
    cases = [json.loads(line) for line in data.splitlines() if line.strip()][:args.limit]
    if not cases or args.limit is not None and args.limit < 1:
        p.error("provide at least one question")
    if any(answer(case["answer"]) is None for case in cases):
        p.error("each answer must have a GSM8K final numeric answer line")
    engine, _ = load_decoder(args.target, args.draft, precision="dense", dtype=getattr(torch, args.dtype))
    result = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  target=Path(args.target).name, draft=Path(args.draft).name,
                  dataset_sha256=hashlib.sha256(data).hexdigest(), questions=len(cases),
                  max_new_tokens=args.tokens, draft_length=args.draft_length,
                  answer_rule="last standalone #### numeric line; missing format scores zero",
                  packed_projections=[], runs=[], summary=[])
    prompts = [c["question"] + "\nGive your final numeric answer on a line starting with ####.\n" for c in cases]
    for precision in ("dense_" + args.dtype, "nvfp4_" + args.dtype):
        if precision.startswith("nvfp4"):
            result["packed_projections"] = pack_projections(engine.target, "min_error_neighbors")
        for temp in args.temperatures:
            modes = [("target_only", 0, False, 0.), ("exact", args.draft_length, False, 0.)]
            if precision.startswith("nvfp4") and temp > 0:
                modes.extend([("reset", args.draft_length, True, 0.),
                              ("ears", args.draft_length, False, args.beta),
                              ("coupled", args.draft_length, True, args.beta)])
            greedy = {}
            for mode, k, reset, beta in modes:
                policy = Policy(temperature=temp, reset=reset, beta=beta, reference_entropy=args.reference_entropy)
                # Different prompt and terminal verification lengths select different
                # compiled kernels. Warm those operations before collecting each request.
                times, scores, lengths, proposed, accepted = [], [], [], 0, 0
                decode_tpot, first_token_times = [], []
                rounds = 0
                for i, prompt in enumerate(prompts):
                    engine.generate(prompt, args.tokens, k, policy, args.seed+i)
                    run = engine.generate(prompt, args.tokens, k, policy, args.seed+i)
                    if temp == 0:
                        if k == 0:
                            greedy[i] = run["token_ids"]
                        else:
                            run["greedy_aligned_token_matches"] = sum(a == b for a,b in zip(greedy[i], run["token_ids"]))
                            run["greedy_comparison_length"] = max(len(greedy[i]), len(run["token_ids"]))
                            run["greedy_identical_sequence"] = run["token_ids"] == greedy[i]
                    expected = answer(cases[i]["answer"])
                    prediction = answer(run["completion"])
                    correct = prediction == expected
                    run.update(question_index=i, precision=precision, mode=mode, expected=str(expected),
                               parsed=str(prediction) if prediction is not None else None, correct=correct)
                    times.append(run["seconds"])
                    scores.append(correct)
                    lengths.append(len(run["token_ids"]))
                    steps = run["steps"]
                    rounds += len(steps)
                    first_token_times.append(steps[0]["ready_seconds"] * 1000)
                    remaining = len(run["token_ids"]) - steps[0]["emitted"]
                    if remaining:
                        decode_tpot.append(1000 * (steps[-1]["ready_seconds"] - steps[0]["ready_seconds"]) / remaining)
                    proposed += sum(step["proposed"] for step in run["steps"])
                    accepted += sum(step["accepted"] for step in run["steps"])
                    result["runs"].append(run)
                percentiles = {}
                if decode_tpot:
                    values = torch.tensor(decode_tpot, dtype=torch.float64)
                    for percentile in (50, 95, 99):
                        percentiles[f"p{percentile}"] = torch.quantile(values, percentile / 100).item()
                result["summary"].append(dict(precision=precision, mode=mode, temperature=temp,
                    request_decode_tpot_ms=percentiles, median_first_block_ms=statistics.median(first_token_times),
                    verification_rounds=rounds, accepted_per_round=accepted/rounds,
                    correct=sum(scores), questions=len(cases), total_seconds=sum(times),
                    tokens_per_second=sum(lengths)/sum(times), emitted=sum(lengths),
                    median_request_seconds=statistics.median(times), accepted=accepted, proposed=proposed))
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
                print(result["summary"][-1], flush=True)


if __name__ == "__main__":
    main()
