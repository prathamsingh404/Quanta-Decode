"""Compare per-request draft calibration with both fixed routes on real prompts."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from transformers import DynamicCache

from quanta_decode.generate import load_decoder
from quanta_decode.speculative.coupled import Policy


@torch.inference_mode()
def compare_native_logits(engine, prompt, continuation):
    """Measure the effect of evaluating the identical continuation in one target call."""
    inputs = engine.tokenizer(prompt, return_tensors="pt").input_ids.to(engine.device)
    suffix = inputs.new_tensor([continuation])
    pending = torch.cat((inputs[:, -1:], suffix), dim=1)
    outputs = []
    for chunks in ([pending], pending.split(1, dim=1)):
        cache = DynamicCache()
        if inputs.shape[1] > 1:
            engine.target(inputs[:, :-1], past_key_values=cache, use_cache=True)
        scores = [engine.target(tokens, past_key_values=cache, use_cache=True).logits[..., :engine.vocab]
                  for tokens in chunks]
        outputs.append(torch.cat(scores, dim=1).float())
    block, direct = outputs
    delta = (block.softmax(-1) - direct.softmax(-1)).abs().sum(-1) / 2
    return dict(proposal_ids=continuation, max_abs_logit_difference=(block-direct).abs().max().item(),
                total_variation_per_position=delta[0].tolist(),
                greedy_disagreements=(block.argmax(-1) != direct.argmax(-1)).sum().item())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", required=True)
    p.add_argument("--draft", required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--limit", type=int, default=3)
    p.add_argument("--width", type=int, default=4)
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--temperatures", type=float, nargs="+", default=[0., .8])
    p.add_argument("--precision", choices=("dense", "nvfp4", "adaptive_fp4", "native_w4a4"), default="nvfp4")
    args = p.parse_args()
    if min(args.limit, args.tokens, args.width, args.repeat) < 1:
        p.error("limit, token budget, width and repeats must be positive")
    data = args.dataset.read_bytes()
    prompts = [json.loads(row)["question"] for row in data.splitlines() if row.strip()][:args.limit]
    if not prompts:
        p.error("dataset is empty")
    engine, layers = load_decoder(args.target, args.draft, precision=args.precision)
    report = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), precision=args.precision,
                  dtype="float16", target=Path(args.target).name, draft=Path(args.draft).name,
                  dataset_sha256=hashlib.sha256(data).hexdigest(), projections=len(layers),
                  max_new_tokens=args.tokens, width=args.width, runs=[], summary=[])
    routes = ["direct", "fixed", "adaptive"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    mismatch = False
    for temperature in args.temperatures:
        policy = Policy(temperature=temperature)
        for index, prompt in enumerate(prompts):
            for repeat in range(-1, args.repeat):
                # Discard one warm-up per prompt, temperature and route. Rotate
                # timed order so the same route need not follow a cold GPU.
                offset = (index + repeat) % len(routes)
                greedy = {}
                for route in routes[offset:] + routes[:offset]:
                    run = engine.generate(prompt, args.tokens, 0 if route == "direct" else args.width,
                                          policy, index, adaptive_draft=route == "adaptive")
                    if repeat >= 0:
                        run.update(route=route, prompt_index=index, repeat=repeat)
                        report["runs"].append(run)
                    if temperature == 0:
                        greedy[route] = run["token_ids"]
                if greedy and any(ids != greedy["direct"] for ids in greedy.values()):
                    mismatch = True
            if temperature == 0 and args.precision in ("native_w4a4", "adaptive_fp4"):
                comparison = compare_native_logits(engine, prompt, greedy["direct"][:args.width])
                inputs = engine.tokenizer(prompt, return_tensors="pt").to(engine.device)
                with torch.inference_mode():
                    stock = engine.target.generate(**inputs, max_new_tokens=args.tokens, do_sample=False,
                                                   pad_token_id=engine.tokenizer.eos_token_id)
                stock_ids = stock[0, inputs.input_ids.size(1):].tolist()
                stock_match = stock_ids == greedy["direct"]
                mismatch |= not stock_match
                report.setdefault("block_vs_single_row", []).append(dict(prompt_index=index, **comparison,
                    transformers_greedy_ids=stock_ids, matches_transformers=stock_match))
            print(f"finished {index+1}/{len(prompts)} at T={temperature}", flush=True)
        for route in routes:
            group = [r for r in report["runs"] if r["route"] == route and r["policy"]["temperature"] == temperature]
            elapsed = sum(r["seconds"] for r in group)
            emitted = sum(len(r["token_ids"]) for r in group)
            report["summary"].append(dict(temperature=temperature, route=route, requests=len(group),
                                          tokens_per_second=emitted/elapsed, seconds=elapsed, tokens=emitted))
        report["greedy_identical"] = None if 0 not in args.temperatures else not mismatch
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if mismatch:
        raise SystemExit("greedy token IDs differ between routes; inspect the recorded sequences")


if __name__ == "__main__":
    main()
