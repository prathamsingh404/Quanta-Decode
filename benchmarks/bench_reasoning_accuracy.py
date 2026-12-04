"""Score actual chat-model completions on a shared GSM8K test subset."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch

from benchmarks.bench_speculative_e2e import answer, explicit_final
from quanta_decode.generate import load_decoder, pack_projections
from quanta_decode.speculative.coupled import Policy


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", required=True)
    p.add_argument("--draft", help="omit for target-only evaluation")
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--limit", type=int, default=5)
    p.add_argument("--tokens", type=int, default=192)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--temperature", type=float, default=.8)
    p.add_argument("--beta", type=float, default=.1)
    p.add_argument("--relaxation-budget", type=float, help="request-wide cap for EARS and coupled modes")
    p.add_argument("--draft-length", type=int, default=4)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--modes", nargs="+", choices=("target_only", "exact", "adaptive", "reset", "ears", "coupled"),
                   help="override the default policy grid for each requested precision")
    p.add_argument("--precisions", nargs="+", choices=("dense", "nvfp4", "native_w4a4", "rowwise_w4a4", "adaptive_fp4"),
                   default=["dense", "nvfp4", "native_w4a4"])
    args = p.parse_args()
    if args.draft is None:
        if args.modes and set(args.modes) != {"target_only"}:
            p.error("a speculative mode requires --draft")
        args.modes = ["target_only"]
    if args.modes and set(args.modes) == {"target_only"}:
        args.draft_length = 0
    elif args.draft_length <= 0:
        p.error("a speculative mode requires positive --draft-length")
    if min(args.limit, args.tokens) < 1:
        p.error("provide a positive sample and token budget")
    data = args.dataset.read_bytes()
    cases = [json.loads(line) for line in data.splitlines() if line.strip()][:args.limit]
    if not cases or any(answer(case["answer"]) is None for case in cases):
        p.error("dataset requires GSM8K questions with labelled final answers")
    engine, _ = load_decoder(args.target, args.draft, precision="dense", dtype=torch.bfloat16)
    prompts = [engine.tokenizer.apply_chat_template(
        [{"role": "user", "content": c["question"] +
          "\nSolve the problem step by step. End with a separate line containing #### and the final number."}],
        tokenize=False, add_generation_prompt=True) for c in cases]
    report = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  target=Path(args.target).name, draft=Path(args.draft).name if args.draft else None,
                  dataset_sha256=hashlib.sha256(data).hexdigest(), subset="first questions in file order",
                  questions=len(cases), max_new_tokens=args.tokens, dtype="bfloat16", seed=args.seed,
                  draft_length=args.draft_length, temperature=args.temperature,
                  answer_rule="last standalone #### numeric line",
                  secondary_answer_rule="strict result, otherwise a terminal Final answer: number or boxed number",
                  packed_projections=[], runs=[], summary=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    previous = "dense"
    for precision in dict.fromkeys(args.precisions):
        if previous != "dense":
            del engine
            engine, _ = load_decoder(args.target, args.draft, precision="dense", dtype=torch.bfloat16)
        if precision != "dense":
            report["packed_projections"] = pack_projections(engine.target, "min_error_neighbors", precision)
        previous = precision
        modes = args.modes or (("exact", "ears", "coupled") if precision == "nvfp4" else ("exact",))
        for mode in modes:
            parsed = correct = 0
            secondary_correct = 0
            outcomes = Counter()
            relaxed = mode in ("ears", "coupled")
            policy = Policy(temperature=args.temperature, reset=mode in ("reset", "coupled"),
                            beta=args.beta if relaxed else 0., relaxation_budget=args.relaxation_budget if relaxed else None)
            for i, prompt in enumerate(prompts):
                width = 0 if mode == "target_only" else args.draft_length
                run = engine.generate(prompt, args.tokens, width, policy, args.seed+i,
                                      add_special_tokens=False, adaptive_draft=mode == "adaptive")
                prediction, expected = answer(run["completion"]), answer(cases[i]["answer"])
                secondary = prediction if prediction is not None else explicit_final(run["completion"])
                status = ("correct" if prediction == expected else "wrong_number" if prediction is not None
                          else "missing_at_" + run["finish_reason"])
                outcomes[status] += 1
                secondary_correct += int(secondary == expected)
                run.update(index=i, precision=precision, mode=mode, draft_length=width, expected=str(expected),
                           prediction=None if prediction is None else str(prediction), correct=prediction == expected,
                           strict_outcome=status, secondary_prediction=None if secondary is None else str(secondary))
                parsed += int(prediction is not None)
                correct += int(prediction == expected)
                report["runs"].append(run)
                print(f"{precision} {mode} {i+1}/{len(cases)} parsed={prediction} expected={expected}", flush=True)
            report["summary"].append(dict(precision=precision, mode=mode, parsed=parsed, correct=correct,
                                          strict_outcomes=dict(outcomes), secondary_correct=secondary_correct,
                                          questions=len(cases)))
            args.output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
