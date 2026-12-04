"""Check FP4 verification and rollback at local-attention and native tile boundaries."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from transformers import DynamicCache

from quanta_decode.generate import load_decoder
from quanta_decode.ops.gpt_neo_verify import prefix_scores, supports_prefix_verification


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    data = args.dataset.read_bytes()
    questions = [json.loads(row)["question"] for row in data.splitlines() if row.strip()]
    report = dict(target=Path(args.target).name, gpu=torch.cuda.get_device_name(),
                  torch=str(torch.__version__), dataset_sha256=hashlib.sha256(data).hexdigest(), cases=[])
    for dtype in (torch.float16, torch.bfloat16):
        engine, _ = load_decoder(args.target, precision="rowwise_w4a4", dtype=dtype)
        if not supports_prefix_verification(engine.target):
            parser.error("the target requires the GPT-Neo eager attention backend")
        window = engine.target.config.window_size
        widths = (4, 16, 17)
        prefix_lengths = (window-1, window+1)
        tokens = engine.tokenizer.encode("\n".join(questions), add_special_tokens=False, truncation=True,
                                         max_length=max(prefix_lengths) + max(widths) + 1)
        # Use real text spanning the transition to sliding-window attention.
        for length in prefix_lengths:
            for width in widths:
                if len(tokens) < length + width + 1:
                    parser.error("dataset is too short to cover the tested boundaries")
                sample = torch.tensor([tokens[:length+width+1]], device=engine.device)
                prefix, tail = sample[:, :length], sample[:, length:-1]
                caches = [DynamicCache(), DynamicCache()]
                for cache in caches:
                    engine.target(prefix, past_key_values=cache, use_cache=True)
                def forward(ids, cache):
                    return engine.target(ids, past_key_values=cache, use_cache=True).logits
                grouped = prefix_scores(engine.target, tail, caches[0], engine.vocab)
                serial = torch.cat([forward(row, caches[1])[..., :engine.vocab] for row in tail.split(1, dim=1)], dim=1)
                equal_cache = all(torch.equal(a.keys, b.keys) and torch.equal(a.values, b.values)
                                  for a, b in zip(caches[0].layers, caches[1].layers))
                kept = width//2
                for cache in caches:
                    cache.crop(length + kept)
                # Same real replacement token on both branches after a partial commit.
                restored = [forward(sample[:, -1:], cache) for cache in caches]
                case = dict(dtype=str(dtype), prefix_length=length, width=width, kept=kept,
                            logits_equal=torch.equal(grouped, serial), cache_equal=equal_cache,
                            max_logit_difference=(grouped.float()-serial.float()).abs().max().item(),
                            rollback_logits_equal=torch.equal(*restored))
                report["cases"].append(case)
                print(case, flush=True)
        del engine
    report["passed"] = all(c["logits_equal"] and c["cache_equal"] and c["rollback_logits_equal"]
                           for c in report["cases"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not report["passed"]:
        raise SystemExit("prefix verification differs from the reference")


if __name__ == "__main__":
    main()
