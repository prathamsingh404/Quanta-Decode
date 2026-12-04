"""Measure teacher-forced probabilities of actual GSM8K worked answers."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from quanta_decode.generate import pack_projections


def score_answer(model, ids, start, vocab, full_prefill):
    # Match generation's prefill boundary. A native FP4 activation scale is
    # shared across rows, so passing the entire gold answer leaks future tokens
    # into scores for earlier positions, even under a causal attention mask.
    cache = DynamicCache()
    first = None
    if full_prefill:
        first = model(ids[:, :start], past_key_values=cache, use_cache=True).logits[:, -1, :vocab].float()
    elif start > 1:
        model(ids[:, :start-1], past_key_values=cache, use_cache=True)
    predictions, losses = [], []
    for pos in range(start, ids.size(1)):
        if first is not None:
            scores, first = first, None
        else:
            scores = model(ids[:, pos-1:pos], past_key_values=cache, use_cache=True).logits[:, 0, :vocab].float()
        losses.append(torch.nn.functional.cross_entropy(scores, ids[:, pos]))
        predictions.append(scores.argmax(-1))
    return torch.cat(predictions), torch.stack(losses).double().sum().item()


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", required=True)
    p.add_argument("--dataset", required=True, type=Path)
    p.add_argument("--limit", default=20, type=int)
    p.add_argument("--offset", default=0, type=int)
    p.add_argument("--compare", nargs="+", choices=("nvfp4", "native_w4a4", "rowwise_w4a4"),
                   default=("nvfp4", "native_w4a4"), help="precisions to compare with the dense reference")
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    data = args.dataset.read_bytes()
    cases = [json.loads(row) for row in data.splitlines() if row.strip()][args.offset:args.offset+args.limit]
    if not cases or args.limit < 1 or args.offset < 0:
        p.error("provide at least one question")
    tokenizer = AutoTokenizer.from_pretrained(args.target)
    report = dict(gpu=torch.cuda.get_device_name(), target=Path(args.target).name, dtype="bfloat16",
                  torch=str(torch.__version__), dataset_sha256=hashlib.sha256(data).hexdigest(),
                  questions=len(cases), dataset_offset=args.offset, method="single-token cached teacher forcing over complete worked answers including GSM8K calculator annotations",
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
    for precision in ("dense", *dict.fromkeys(args.compare)):
        model = AutoModelForCausalLM.from_pretrained(args.target, dtype=torch.bfloat16).eval().cuda()
        if precision != "dense":
            pack_projections(model, "min_error_neighbors", precision)
        total_tokens = reference_matches = answer_matches = 0
        total_nll = 0.
        for i, (ids, start) in enumerate(examples):
            target = ids[0, start:]
            top, nll = score_answer(model, ids, start, len(tokenizer), precision in ("native_w4a4", "rowwise_w4a4"))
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
