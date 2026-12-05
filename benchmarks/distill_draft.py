"""Fit a pretrained draft to the deployed quantized target on real question prompts."""
import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from transformers import DynamicCache

from quanta_decode.generate import load_decoder
from quanta_decode.speculative.coupled import draw


@torch.no_grad()
def collect(engine, question, steps, temperature, seed):
    ids = engine.tokenizer(question, return_tensors="pt").input_ids.to(engine.device)
    if ids.size(1) == 0 or ids.size(1) + steps > min(
        engine.target.config.max_position_embeddings, engine.draft.config.max_position_embeddings
    ):
        raise ValueError("question is empty or exceeds the target or draft context budget")
    rng = torch.Generator(device=engine.device).manual_seed(seed)
    cache = DynamicCache()
    current = ids
    scores, generated = [], []
    for _ in range(steps):
        logits = engine.target(current, past_key_values=cache, use_cache=True).logits[:, -1, :engine.vocab]
        current = draw((logits.float() / temperature).softmax(-1), rng)[:, None]
        scores.append(logits.cpu())
        generated.append(current.item())
        if generated[-1] in engine.eos:
            break
    # The final prediction sees only earlier sampled tokens.
    inputs = torch.cat((ids, ids.new_tensor([generated[:-1]])), dim=1).cpu()
    return inputs, torch.cat(scores), generated


def distributions(student, record, temperature):
    inputs, teacher_logits, _ = record
    device = student.device
    scores = student(inputs.to(device), use_cache=False).logits[0, -len(teacher_logits):, :teacher_logits.size(-1)]
    return (scores.float() / temperature).log_softmax(-1), (teacher_logits.to(device).float() / temperature).softmax(-1)


@torch.no_grad()
def evaluate(student, records, temperature):
    student.eval()
    rows = []
    for record in records:
        log_q, p = distributions(student, record, temperature)
        rows.append(dict(tokens=len(p), overlap_sum=torch.minimum(p, log_q.exp()).sum().item(),
                         kl_sum=F.kl_div(log_q, p, reduction="sum").item(),
                         top1_matches=(log_q.argmax(-1) == p.argmax(-1)).sum().item()))
    n = sum(r["tokens"] for r in rows)
    return dict(positions=n, overlap=sum(r["overlap_sum"] for r in rows)/n,
                mean_kl=sum(r["kl_sum"] for r in rows)/n, top1=sum(r["top1_matches"] for r in rows)/n,
                rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, type=Path)
    parser.add_argument("--draft", required=True, type=Path)
    parser.add_argument("--train-data", required=True, type=Path, help="GSM8K training split JSONL")
    parser.add_argument("--checkpoint", required=True, type=Path, help="new local checkpoint directory")
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--train", type=int, default=64)
    parser.add_argument("--validation", type=int, default=16)
    parser.add_argument("--steps", type=int, default=16, help="maximum teacher-generated tokens per question")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=.8)
    parser.add_argument("--lr", type=float, default=.00025)
    parser.add_argument("--objective", choices=("forward_kl", "total_variation"), default="forward_kl")
    parser.add_argument("--seed", type=int, default=109)
    args = parser.parse_args()
    if min(args.train, args.validation, args.steps, args.epochs) < 1 or not all(
        math.isfinite(val) and val > 0 for val in (args.temperature, args.lr)
    ):
        parser.error("counts, learning rate and temperature must be positive and finite")
    if args.checkpoint.exists():
        parser.error("provide a new directory for the trained checkpoint")
    torch.manual_seed(args.seed)
    data = args.train_data.read_bytes()
    questions = [json.loads(row)["question"] for row in data.splitlines() if row.strip()]
    # Distinct prompt text across both partitions. Persist original source row indices.
    unique = {}
    for i, question in enumerate(questions):
        unique.setdefault(question.strip(), i)
    rng = random.Random(args.seed)
    chosen = rng.sample(list(unique.values()), args.train + args.validation)
    engine, layers = load_decoder(args.target, args.draft, precision="rowwise_w4a4")
    records = [collect(engine, questions[i], args.steps, args.temperature, args.seed+i) for i in chosen]
    training, validation = records[:args.train], records[args.train:]
    student = engine.draft
    report = dict(target=args.target.name, base_draft=args.draft.name, target_precision="rowwise_w4a4",
                  packed_layers=len(layers), seed=args.seed, train_sha256=hashlib.sha256(data).hexdigest(),
                  source_rows=chosen, train_count=args.train, validation_count=args.validation,
                  sampled_ids=[r[2] for r in records], torch=str(torch.__version__), transformers=transformers.__version__,
                  gpu=torch.cuda.get_device_name(), temperature=args.temperature, steps=args.steps,
                  lr=args.lr, epochs=args.epochs, objective=args.objective,
                  validation_before=evaluate(student, validation, args.temperature))
    student.float().train()
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr)
    report["training_loss_by_epoch"] = []
    for _ in range(args.epochs):
        indices = list(range(len(training)))
        rng.shuffle(indices)
        losses = []
        for i in indices:
            log_q, p = distributions(student, training[i], args.temperature)
            if args.objective == "forward_kl":
                loss = F.kl_div(log_q, p, reduction="batchmean")
            else:
                loss = .5 * (log_q.exp() - p).abs().sum(-1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.item())
        report["training_loss_by_epoch"].append(sum(losses)/len(losses))
    student.half().eval()
    report["validation_after"] = evaluate(student, validation, args.temperature)
    args.checkpoint.mkdir(parents=True, exist_ok=False)
    student.save_pretrained(args.checkpoint)
    engine.tokenizer.save_pretrained(args.checkpoint)
    report["weight_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in sorted(args.checkpoint.glob("*.safetensors"))}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for key in ("validation_before", "validation_after"):
        print(key, {k:v for k,v in report[key].items() if k != "rows"})


if __name__ == "__main__":
    main()
