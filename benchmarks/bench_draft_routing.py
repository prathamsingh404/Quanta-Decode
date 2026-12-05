"""Compare per-request draft calibration with both fixed routes on real prompts."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from transformers import DynamicCache

from quanta_decode.generate import load_decoder
from quanta_decode.ops.gpt_neo_verify import prefix_scores, supports_prefix_verification
from quanta_decode.speculative.coupled import Policy


@torch.inference_mode()
def compare_native_logits(engine, prompt, continuation):
    """Measure the effect of evaluating the identical continuation in one target call."""
    inputs = engine.tokenizer(prompt, return_tensors="pt").input_ids.to(engine.device)
    pending = inputs.new_tensor([continuation])
    if not pending.size(1):
        raise ValueError("the decode intervention requires at least one generated token")
    def score(chunks, grouped=False):
        cache = DynamicCache()
        engine.target(inputs, past_key_values=cache, use_cache=True)
        scores = [prefix_scores(engine.target, tokens, cache, engine.vocab) if grouped else
                  engine.target(tokens, past_key_values=cache, use_cache=True).logits[..., :engine.vocab] for tokens in chunks]
        return torch.cat(scores, dim=1).float(), cache
    block, _ = score([pending])
    direct, reference_cache = score(pending.split(1, dim=1))
    delta = (block.softmax(-1) - direct.softmax(-1)).abs().sum(-1) / 2
    # Same tensor shape and identical context for the first prediction. Only
    # the later tokens change, using tokens already present in the real prompt.
    suffix = pending[:, 1:]
    other = inputs[:, :suffix.size(1)]
    intervention = None
    if other.shape == suffix.shape and not torch.equal(other, suffix):
        changed, _ = score([torch.cat((pending[:, :1], other), dim=1)])
        p, q = block[:, 0], changed[:, 0]
        intervention = dict(alternative_ids=other[0].tolist(), first_logits_identical=torch.equal(p, q),
                            first_max_abs_delta=(p-q).abs().max().item(),
                            first_total_variation=(p.softmax(-1)-q.softmax(-1)).abs().sum().item()/2)
    grouped_check = None
    if supports_prefix_verification(engine.target):
        verified, grouped_cache = score([pending], grouped=True)
        grouped_check = dict(logits_identical=torch.equal(verified, direct),
                             max_abs_logit_difference=(verified-direct).abs().max().item(),
                             cache_identical=all(torch.equal(a.keys, b.keys) and torch.equal(a.values, b.values)
                                                 for a,b in zip(reference_cache.layers, grouped_cache.layers)))
    return dict(proposal_ids=continuation, prefill_tokens=inputs.size(1), first_decode_input=continuation[0],
                max_abs_logit_difference=(block-direct).abs().max().item(),
                total_variation_per_position=delta[0].tolist(),
                greedy_disagreements=(block.argmax(-1) != direct.argmax(-1)).sum().item(),
                changed_suffix=intervention, prefix_verification=grouped_check)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", required=True)
    p.add_argument("--draft", required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--limit", type=int, default=3)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--width", type=int, default=4)
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--compare-serial", action="store_true", help="pair grouped verification with the same rowwise target run serially")
    p.add_argument("--temperatures", type=float, nargs="+", default=[0., .8])
    p.add_argument("--precision", choices=("dense", "nvfp4", "adaptive_fp4", "native_w4a4", "rowwise_w4a4"), default="nvfp4")
    args = p.parse_args()
    if args.compare_serial and args.precision != "rowwise_w4a4":
        p.error("--compare-serial requires --precision rowwise_w4a4")
    if min(args.limit, args.tokens, args.width, args.repeat) < 1:
        p.error("limit, token budget, width and repeats must be positive")
    data = args.dataset.read_bytes()
    if args.offset < 0:
        p.error("offset must be nonnegative")
    prompts = [json.loads(row)["question"] for row in data.splitlines() if row.strip()][args.offset:args.offset+args.limit]
    if not prompts:
        p.error("dataset is empty")
    engine, layers = load_decoder(args.target, args.draft, precision=args.precision)
    report = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), precision=args.precision,
                  dtype="float16", target=Path(args.target).name, draft=Path(args.draft).name,
                  dataset_sha256=hashlib.sha256(data).hexdigest(), projections=len(layers),
                  max_new_tokens=args.tokens, width=args.width, dataset_offset=args.offset, runs=[], summary=[])
    routes = ["direct", "fixed", "adaptive"]
    if args.compare_serial:
        if not supports_prefix_verification(engine.target):
            p.error("this architecture has no grouped rowwise verifier")
        routes.append("fixed_serial")
        report["paired_fixed_identical"] = True
    args.output.parent.mkdir(parents=True, exist_ok=True)
    mismatch = False
    for temperature in args.temperatures:
        policy = Policy(temperature=temperature)
        for index, prompt in enumerate(prompts):
            for repeat in range(-1, args.repeat):
                # Discard one warm-up per prompt, temperature and route. Rotate
                # timed order so the same route need not follow a cold GPU.
                offset = (index + repeat) % len(routes)
                ids = {}
                for route in routes[offset:] + routes[:offset]:
                    run = engine.generate(prompt, args.tokens, 0 if route == "direct" else args.width,
                                          policy, index, adaptive_draft=route == "adaptive",
                                          serial_verification=route == "fixed_serial")
                    if repeat >= 0:
                        run.update(route=route, prompt_index=index, repeat=repeat)
                        report["runs"].append(run)
                    ids[route] = run["token_ids"]
                if args.compare_serial and ids["fixed"] != ids["fixed_serial"]:
                    report["paired_fixed_identical"] = False
                if temperature == 0 and any(tokens != ids["direct"] for tokens in ids.values()):
                    mismatch = True
            if temperature == 0 and args.precision in ("native_w4a4", "rowwise_w4a4", "adaptive_fp4"):
                comparison = compare_native_logits(engine, prompt, ids["direct"][:args.width])
                inputs = engine.tokenizer(prompt, return_tensors="pt").to(engine.device)
                with torch.inference_mode():
                    stock = engine.target.generate(**inputs, max_new_tokens=args.tokens, do_sample=False,
                                                   pad_token_id=engine.tokenizer.eos_token_id)
                stock_ids = stock[0, inputs.input_ids.size(1):].tolist()
                stock_match = stock_ids == ids["direct"]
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
    if report.get("paired_fixed_identical") is False:
        raise SystemExit("grouped and serial verification emitted different seeded samples")
    for case in report.get("block_vs_single_row", []):
        check = case["prefix_verification"]
        if check and not (check["logits_identical"] and check["cache_identical"]):
            raise SystemExit("grouped logits or KV cache differ from the sequential reference")


if __name__ == "__main__":
    main()
