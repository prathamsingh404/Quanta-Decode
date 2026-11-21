"""Measure teacher-forced probabilities of actual GSM8K worked answers."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from quanta_decode.generate import pack_projections


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", required=True)
    p.add_argument("--dataset", required=True, type=Path)
    p.add_argument("--limit", default=20, type=int)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    data = args.dataset.read_bytes()
    cases = [json.loads(row) for row in data.splitlines() if row.strip()][:args.limit]
    if not cases or args.limit < 1:
        p.error("provide at least one question")
    tokenizer = AutoTokenizer.from_pretrained(args.target)
    report = dict(gpu=torch.cuda.get_device_name(), target=Path(args.target).name, dtype="bfloat16",
                  torch=str(torch.__version__), dataset_sha256=hashlib.sha256(data).hexdigest(),
                  questions=len(cases), method="teacher-forced complete worked answers including GSM8K calculator annotations",
                  rows=[], summary=[])
    examples = []
    for c in cases:
        prefix = tokenizer.apply_chat_template([{"role":"user", "content":c["question"]}],
                                               add_generation_prompt=True, tokenize=True)
        expected = tokenizer.encode(c["answer"], add_special_tokens=False)
        if not prefix or not expected:
            raise ValueError("model tokenizer produced an empty prefix or answer")
        examples.append((torch.tensor([prefix + expected], device="cuda"), len(prefix)))
    reference = []
    for precision in ("dense", "nvfp4", "native_w4a4"):
        model = AutoModelForCausalLM.from_pretrained(args.target, dtype=torch.bfloat16).eval().cuda()
        if precision != "dense":
            pack_projections(model, "min_error_neighbors", precision)
        total_tokens = reference_matches = answer_matches = 0
        total_nll = 0.
        for i, (ids, start) in enumerate(examples):
            target = ids[0, start:]
            logits = model(ids, use_cache=False).logits[0, start-1:-1].float()
            nll = torch.nn.functional.cross_entropy(logits, target, reduction="sum").item()
            top = logits.argmax(-1)
            if precision == "dense":
                reference.append(top.clone())
            same = (reference[i] == top).sum().item()
            correct = (target == top).sum().item()
            total_tokens += target.numel()
            reference_matches += same
            answer_matches += correct
            total_nll += nll
            report["rows"].append(dict(index=i, precision=precision, answer_tokens=target.numel(),
                                     total_nll=nll, dense_top1_matches=same, reference_top1_matches=correct))
        report["summary"].append(dict(precision=precision, answer_tokens=total_tokens,
                                      mean_nll_nats=total_nll/total_tokens, perplexity=math.exp(total_nll/total_tokens),
                                      dense_top1_agreement=reference_matches/total_tokens,
                                      reference_top1_accuracy=answer_matches/total_tokens))
        del model
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
        print(report["summary"][-1], flush=True)


if __name__ == "__main__":
    main()
