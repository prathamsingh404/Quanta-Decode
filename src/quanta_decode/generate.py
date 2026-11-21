"""Generate text from real causal language models using packed target projections."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from quanta_decode.ops.gemv_cuda import NVFP4Linear
from quanta_decode.speculative.coupled import Policy, ReSETState, draw, verify


def delimiter_transitions(pieces, markers, device):
    """Match delimiters even when a tokenizer splits them across multiple tokens."""
    prefixes = {m[:i] for m in markers for i in range(1, len(m))}
    states = ["", *sorted(prefixes, key=lambda s: (-len(s), s))]
    table = []
    for prefix in states:
        row = []
        for piece in pieces:
            text = prefix + piece
            hit = any(marker in text for marker in markers)
            following = next((i for i in range(1, len(states)) if text.endswith(states[i])), 0)
            row.append(following + len(states)*hit)
        table.append(row)
    return torch.tensor(table, device=device, dtype=torch.int32)


@torch.inference_mode()
def pack_projections(model, policy, precision="nvfp4"):
    if precision not in ("nvfp4", "native_w4a4", "adaptive_fp4"):
        raise ValueError("unsupported packed projection precision")
    if precision != "nvfp4":
        from quanta_decode.ops.native_fp4 import NativeFP4Linear
    output_head = model.get_output_embeddings()
    names = []
    for name, layer in list(model.named_modules()):
        if isinstance(layer, torch.nn.Linear) and layer is not output_head:
            replacement = (NativeFP4Linear(layer, policy, adaptive_precision=precision == "adaptive_fp4") if precision != "nvfp4" else
                           NVFP4Linear.from_float(layer, scale_policy=policy))
            model.set_submodule(name, replacement)
            names.append(name)
    if not names:
        raise ValueError("no supported decoder Linear projections found")
    return names


class Decoder:
    def __init__(self, target, draft, tokenizer, boundary_markers=("\n\n", "</think>")):
        self.target, self.draft, self.tokenizer = target, draft, tokenizer
        self.device = next(target.parameters()).device
        self.vocab = len(tokenizer)
        # The tokenizer determines actual IDs, including merged delimiter tokens.
        pieces = tokenizer.batch_decode([[i] for i in range(self.vocab)], clean_up_tokenization_spaces=False)
        self.boundaries = delimiter_transitions(pieces, boundary_markers, self.device)
        eos = target.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [] if eos is None else [eos])

    @torch.inference_mode()
    def generate(self, prompt, max_new_tokens, draft_length, policy, seed, *, add_special_tokens=True):
        if max_new_tokens < 1 or draft_length < 0:
            raise ValueError("positive generation budget and nonnegative draft length required")
        ids = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=add_special_tokens).input_ids.to(self.device)
        prompt_len = ids.shape[1]
        if prompt_len == 0:
            raise ValueError("prompt must tokenize to at least one token")
        for model in (self.target, self.draft) if draft_length else (self.target,):
            if prompt_len + max_new_tokens > getattr(model.config, "max_position_embeddings", float("inf")):
                raise ValueError("requested generation exceeds model context")
        rng = torch.Generator(device=self.device).manual_seed(seed)
        state = ReSETState(1, policy.window, self.device)
        target_cache, draft_cache = DynamicCache(), DynamicCache()
        steps = []
        generated = []
        torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        # Prefill the shared prompt once, independently of the speculation width.
        # Keep its last token pending to predict the first generated token.
        if prompt_len > 1:
            self.target(ids[:, :-1], past_key_values=target_cache, use_cache=True)
            if draft_length:
                self.draft(ids[:, :-1], past_key_values=draft_cache, use_cache=True)
        while len(generated) < max_new_tokens:
            k = min(draft_length, max_new_tokens - len(generated) - 1)
            proposed, distributions = [], []
            next_input = ids[:, draft_cache.get_seq_length():]
            for _ in range(k):
                logits = self.draft(next_input, past_key_values=draft_cache, use_cache=True).logits[:, -1, :self.vocab]
                if policy.temperature == 0:
                    next_id = logits.argmax(-1)
                else:
                    prob = (logits.float() / policy.temperature).softmax(-1)
                    distributions.append(prob)
                    next_id = draw(prob, rng)
                next_input = next_id[:, None]
                proposed.append(next_input)
            candidates = torch.cat(proposed, dim=1) if proposed else ids[:, :0]
            history = torch.cat((ids, candidates), dim=1)
            pending = history[:, target_cache.get_seq_length():]
            logits = self.target(pending, past_key_values=target_cache, use_cache=True).logits[:, -k-1:, :self.vocab]
            # Greedy verification needs only argmax. An expanded empty-stride view
            # supplies the shared shape contract without allocating draft distributions.
            q = (torch.stack(distributions, dim=1) if distributions else
                 logits.new_empty(1).expand(1, k, self.vocab))
            prefix, next_id = verify(logits, history[:, -k-1:], candidates, q, state,
                                     self.boundaries, policy, rng)
            # One synchronization to determine the committed prefix and stop tokens.
            outcome = torch.cat((prefix.long(), next_id, candidates.flatten())).tolist()
            accepted, replacement = outcome[:2]
            tokens = outcome[2:2+accepted] + [replacement]
            eos_index = next((j for j, token in enumerate(tokens) if token in self.eos), None)
            if eos_index is not None:
                tokens = tokens[:eos_index+1]
            steps.append({"proposed": k, "accepted": min(accepted, len(tokens)), "emitted": len(tokens)})
            steps[-1]["ready_seconds"] = time.perf_counter() - start
            generated.extend(tokens)
            if eos_index is not None or len(generated) == max_new_tokens:
                break
            committed_context = ids.shape[1] + accepted
            target_cache.crop(committed_context)
            if k and draft_cache.get_seq_length() > committed_context:
                draft_cache.crop(committed_context)
            ids = torch.cat((history[:, :committed_context], next_id[:, None]), dim=1)
        torch.cuda.synchronize(self.device)
        seconds = time.perf_counter() - start
        return dict(prompt=prompt, prompt_tokens=prompt_len, token_ids=generated,
                    completion=self.tokenizer.decode(generated, skip_special_tokens=True),
                    policy=asdict(policy), seed=seed, steps=steps, seconds=seconds,
                    output_tokens_per_second=len(generated)/seconds)


def load_decoder(target_id, draft_id, target_revision=None, draft_revision=None, precision="nvfp4",
                 scale_policy="min_error_neighbors", dtype=torch.float16):
    if precision not in ("dense", "nvfp4", "native_w4a4", "adaptive_fp4"):
        raise ValueError("unknown target precision")
    tokenizer = AutoTokenizer.from_pretrained(target_id, revision=target_revision)
    draft_tokens = AutoTokenizer.from_pretrained(draft_id, revision=draft_revision)
    if tokenizer.get_vocab() != draft_tokens.get_vocab():
        raise ValueError("draft and target require the same token-to-ID mapping")
    def load(name, revision):
        return AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=dtype).eval().cuda()
    target = load(target_id, target_revision)
    names = pack_projections(target, scale_policy, precision) if precision != "dense" else []
    draft = load(draft_id, draft_revision)
    if min(target.config.vocab_size, draft.config.vocab_size) < len(tokenizer):
        raise ValueError("checkpoint cannot score the tokenizer vocabulary")
    return Decoder(target, draft, tokenizer), names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--draft", required=True)
    parser.add_argument("--target-revision")
    parser.add_argument("--draft-revision")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--draft-length", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--low-temperature", type=float, default=0.2)
    parser.add_argument("--reference-entropy", type=float, default=0.)
    parser.add_argument("--window", type=int, default=16)
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--beta", type=float, default=0.)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--precision", choices=("nvfp4", "native_w4a4", "adaptive_fp4", "dense"), default="nvfp4")
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    engine, projections = load_decoder(args.target, args.draft, args.target_revision,
                                      args.draft_revision, args.precision, dtype=getattr(torch, args.dtype))
    policy = Policy(args.temperature, args.low_temperature, args.reference_entropy,
                    args.window, args.reset, args.beta)
    result = engine.generate(args.prompt, args.max_new_tokens, args.draft_length, policy, args.seed)
    result.update(target=args.target, draft=args.draft, precision=args.precision, dtype=args.dtype,
                  packed_projection_count=len(projections), gpu=torch.cuda.get_device_name())
    output = json.dumps(result, indent=2, ensure_ascii=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
