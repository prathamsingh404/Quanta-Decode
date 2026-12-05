"""Intervene on future tokens while holding the prompt, first input and block shape fixed."""
import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import json
from pathlib import Path
from statistics import median

import torch
from transformers import DynamicCache

from quanta_decode.generate import load_decoder
from quanta_decode.ops.native_fp4 import NativeFP4Linear, activation_global_scale, pack_activations, product


class FixedScaleProjection(torch.nn.Module):
    """Replay one recorded global scale. Local block scales still depend on the actual input."""
    def __init__(self, layer, scale):
        super().__init__()
        self.layer = layer
        self.scale = scale

    def forward(self, x):
        layer = self.layer
        flat = x.reshape(-1, layer.in_features)
        w, s, g = pack_activations(flat, tensor_scale=self.scale)
        y = product(w, s, g, layer.weight_codes, layer.scale_codes,
                    layer.global_scale_bits.view(torch.float32), x.dtype)[:len(flat)]
        if layer.bias is not None:
            y = y + layer.bias
        return y.reshape(*x.shape[:-1], layer.out_features)


@contextmanager
def record_scales(model, names, scales):
    def capture(layer, inputs):
        if layer in scales:
            raise ValueError("the scale intervention requires a single invocation per projection per block")
        scales[layer] = activation_global_scale(inputs[0])
    with ExitStack() as stack:
        for name in names:
            layer = model.get_submodule(name)
            if type(layer) is not NativeFP4Linear or layer.per_row or layer.adaptive_precision:
                raise ValueError("expected a tensor-wide native FP4 projection")
            stack.enter_context(layer.register_forward_pre_hook(capture))
        yield


@contextmanager
def replay_scales(model, names, scales):
    with ExitStack() as stack:
        for name in names:
            layer = model.get_submodule(name)
            model.set_submodule(name, FixedScaleProjection(layer, scales[layer]))
            stack.callback(model.set_submodule, name, layer)
        yield


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", nargs="+", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--offset", type=int, default=160)
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--future", type=int, default=4)
    args = parser.parse_args()
    data = args.dataset.read_bytes()
    questions = [json.loads(row)["question"] for row in data.splitlines() if row.strip()]
    if args.future < 1 or args.limit < 1 or args.offset < 0 or args.offset + args.limit >= len(questions):
        parser.error("reserve one subsequent question for the alternative suffix")
    report = dict(dataset_sha256=hashlib.sha256(data).hexdigest(), gpu=torch.cuda.get_device_name(),
                  torch=str(torch.__version__), dtype="float16", future=args.future, runs=[])
    for path in args.targets:
        for precision in ("dense", "native_w4a4", "rowwise_w4a4"):
            engine, layers = load_decoder(path, precision=precision)
            cases = []
            for i in range(args.offset, args.offset + args.limit):
                ids, other = [engine.tokenizer(q, return_tensors="pt", add_special_tokens=False).input_ids.to(engine.device)
                              for q in questions[i:i+2]]
                if ids.size(1) <= args.future+1 or other.size(1) < args.future:
                    raise ValueError(f"insufficient tokens for intervention on question {i}")
                prefix, tail = ids[:, :-args.future-1], ids[:, -args.future-1:]
                changed = torch.cat((tail[:, :1], other[:, :args.future]), dim=1)
                if torch.equal(tail, changed):
                    cases.append(dict(source_row=i, skipped="identical suffix"))
                    continue
                cache = DynamicCache()
                engine.target(prefix, past_key_values=cache, use_cache=True)

                def first_position(block):
                    cache.crop(prefix.size(1))
                    scores = engine.target(block, past_key_values=cache, use_cache=True).logits[0, 0, :engine.vocab].float()
                    first_kv = [(layer.keys[:, :, prefix.size(1)].clone(), layer.values[:, :, prefix.size(1)].clone())
                                for layer in cache.layers]
                    return scores, first_kv

                scales = {}
                if precision == "native_w4a4":
                    with record_scales(engine.target, layers, scales):
                        a, kv_a = first_position(tail)
                else:
                    a, kv_a = first_position(tail)
                b, kv_b = first_position(changed)
                repeat, kv_repeat = first_position(tail)
                if not torch.equal(a, repeat) or any(not torch.equal(x,z) for u,v in zip(kv_a,kv_repeat)
                                                        for x,z in zip(u,v)):
                    raise RuntimeError(f"identical-input control failed on {path.name} {precision} row {i}")
                cases.append(dict(source_row=i, prefill_tokens=prefix.size(1), original=tail[0].tolist(),
                                  intervention=changed[0].tolist(), logits_equal=torch.equal(a,b),
                                  tv=(a.softmax(-1)-b.softmax(-1)).abs().sum().item()/2,
                                  max_abs_delta=(a-b).abs().max().item(), top_ids=[a.argmax().item(),b.argmax().item()],
                                  changed_cache_layers=sum(any(not torch.equal(x,z) for x,z in zip(u,v))
                                                           for u,v in zip(kv_a,kv_b))))
                if precision == "native_w4a4":
                    with replay_scales(engine.target, layers, scales):
                        original, kv_original = first_position(tail)
                        frozen, kv_frozen = first_position(changed)
                    if not torch.equal(a, original) or any(not torch.equal(x,z) for u,v in zip(kv_a,kv_original)
                                                          for x,z in zip(u,v)):
                        raise RuntimeError("scale replay failed its original-suffix control")
                    cases[-1]["fixed_scale"] = dict(projections=len(scales), logits_equal=torch.equal(a, frozen),
                        tv=(a.softmax(-1)-frozen.softmax(-1)).abs().sum().item()/2,
                        cache_equal=all(torch.equal(x,z) for u,v in zip(kv_a,kv_frozen) for x,z in zip(u,v)))
            valid = [r for r in cases if "skipped" not in r]
            if not valid:
                raise ValueError("no distinct suffix pair was tested")
            summary = dict(tested=len(valid), changed_logits=sum(not r["logits_equal"] for r in valid),
                           changed_top1=sum(r["top_ids"][0]!=r["top_ids"][1] for r in valid),
                           median_tv=median(r["tv"] for r in valid), max_tv=max(r["tv"] for r in valid),
                           changed_cache=sum(r["changed_cache_layers"]>0 for r in valid))
            if precision == "native_w4a4":
                summary["scale_replay_changed_logits"] = sum(not r["fixed_scale"]["logits_equal"] for r in valid)
                summary["scale_replay_changed_cache"] = sum(not r["fixed_scale"]["cache_equal"] for r in valid)
            report["runs"].append(dict(model=path.name, architecture=engine.target.config.model_type,
                                       precision=precision, packed_layers=len(layers), cases=cases, summary=summary))
            print(path.name, precision, summary, flush=True)
            del engine, cache
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    for run in report["runs"]:
        metrics = run["summary"]
        if run["precision"] in ("dense", "rowwise_w4a4") and (metrics["changed_logits"] or metrics["changed_cache"]):
            raise SystemExit(f"future tokens affected {run['architecture']} at {run['precision']}")


if __name__ == "__main__":
    main()
