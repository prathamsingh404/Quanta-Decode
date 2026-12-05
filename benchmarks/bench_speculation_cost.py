"""Measure the draft and verification costs on the same real decode prefixes."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from transformers import DynamicCache

from quanta_decode.generate import load_decoder
from quanta_decode.ops.gpt_neo_verify import prefix_scores, supports_prefix_verification
from quanta_decode.speculative.coupled import Policy


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("target", "draft", "dataset", "output"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--offset", type=int, default=80)
    parser.add_argument("--limit", type=int, default=6)
    parser.add_argument("--widths", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    if min(*args.widths, args.repeat, args.limit) < 1 or args.offset < 0:
        parser.error("positive widths, sample and repeats required")
    data = args.dataset.read_bytes()
    prompts = [json.loads(row)["question"] for row in data.splitlines() if row.strip()]
    if args.offset + args.limit > len(prompts):
        parser.error("requested prompts exceed dataset")
    engine, _ = load_decoder(args.target, args.draft, precision="rowwise_w4a4")
    if not supports_prefix_verification(engine.target):
        parser.error("a supported grouped verifier is required")
    report = dict(target=args.target.name, draft=args.draft.name, device=torch.cuda.get_device_name(),
                  torch=str(torch.__version__), dataset_sha256=hashlib.sha256(data).hexdigest(),
                  dtype="float16", precision="rowwise_w4a4", cases=[])
    for i in range(args.offset, args.offset + args.limit):
        prompt = prompts[i]
        direct = engine.generate(prompt, max(args.widths)+1, 0, Policy(temperature=.8), i)
        prefix = engine.tokenizer(prompt, return_tensors="pt").input_ids.to(engine.device)
        tail = prefix.new_tensor([direct["token_ids"]])
        caches = {}
        for name, model in (("serial", engine.target), ("grouped", engine.target), ("draft", engine.draft)):
            cache = DynamicCache()
            model(prefix, past_key_values=cache, use_cache=True)
            caches[name] = cache
        for width in args.widths:
            case = dict(source_row=i, width=width, prompt_tokens=prefix.size(1), trace=direct["token_ids"])
            report["cases"].append(case)
            if tail.size(1) < width+1:
                case["skipped"] = "target reached EOS before enough decode positions"
                continue
            tokens = tail[:, :width+1]
            elapsed = {name: [] for name in caches}
            for repeat in range(-1, args.repeat):
                names = list(caches)
                shift = (i + repeat) % len(names)
                for name in names[shift:] + names[:shift]:
                    cache = caches[name]
                    cache.crop(prefix.size(1))
                    torch.cuda.synchronize()
                    start = perf_counter()
                    if name == "grouped":
                        scores = prefix_scores(engine.target, tokens, cache, engine.vocab)
                    else:
                        model = engine.draft if name == "draft" else engine.target
                        rows = tokens[:, :width] if name == "draft" else tokens
                        serial = [model(row, past_key_values=cache, use_cache=True).logits[..., :engine.vocab]
                                  for row in rows.split(1, dim=1)]
                    torch.cuda.synchronize()
                    duration = (perf_counter()-start)*1000
                    if repeat >= 0:
                        elapsed[name].append(duration)
                    if repeat == -1 and name == "serial":
                        reference = torch.cat(serial, dim=1)
                    if repeat == -1 and name == "grouped":
                        actual = scores
                if repeat == -1 and not torch.equal(reference, actual):
                    raise RuntimeError(f"grouped verification differs on row {i} width {width}")
            direct_ms = median(elapsed["serial"])/(width+1)
            cost = median(elapsed["draft"]) + median(elapsed["grouped"])
            case.update(milliseconds=elapsed, direct_ms_per_position=direct_ms,
                        break_even_tokens_per_round=cost/direct_ms,
                        ideal_full_acceptance_ratio=(width+1)*direct_ms/cost)
        print(f"finished prompt {i}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
