"""GPU verification for a block of draft tokens followed by a bonus position."""
from dataclasses import dataclass
import math

import torch
import triton
import triton.language as tl


@dataclass(frozen=True)
class Policy:
    temperature: float = 0.8
    low_temperature: float = 0.2
    reference_entropy: float = 0.0
    window: int = 16
    reset: bool = False
    beta: float = 0.0
    relaxation_budget: float | None = None

    def __post_init__(self):
        if not all(math.isfinite(x) for x in (self.temperature, self.low_temperature,
                                               self.reference_entropy, self.beta)):
            raise ValueError("policy parameters must be finite")
        if self.temperature < 0 or self.low_temperature <= 0 or self.window < 1 or not 0 <= self.beta <= 1:
            raise ValueError("invalid temperature, window or relaxation")
        if self.reset and 0 < self.temperature < self.low_temperature:
            raise ValueError("low temperature exceeds the exploration temperature")
        if self.relaxation_budget is not None and not 0 <= self.relaxation_budget <= 1:
            raise ValueError("relaxation_budget must be between zero and one")


class ReSETState:
    def __init__(self, batch, window, device):
        self.ring = torch.zeros(batch, window, device=device)
        self.counts = torch.zeros(batch, 2, dtype=torch.int32, device=device)
        self.sums = torch.zeros(batch, 2, device=device)
        self.delimiter_state = torch.zeros(batch, dtype=torch.int32, device=device)
        self.relaxation_spent = torch.zeros(batch, dtype=torch.float64, device=device)
        self.budget_value = None
        self.budget_tensor = None


@triton.jit
def _statistics(L, IDS, STATS, V: tl.constexpr, K: tl.constexpr, HIGH, LOW,
                RESET: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    raw = tl.load(L + row * V + col, col < V, -float("inf")).to(tl.float32)
    centered = raw - tl.max(raw, 0)
    hot = centered / HIGH
    e = tl.exp(hot)
    z = tl.sum(e, 0)
    # 0 log 0 for padded or filtered entries.
    h = tl.log(z) - tl.sum(tl.where(e > 0, e * hot, 0.), 0) / z
    cold_z = z
    if RESET:
        cold_z = tl.sum(tl.exp(centered / LOW), 0)
    token = tl.load(IDS + row)
    selected = tl.max(tl.where(col == token, centered, -float("inf")), 0)
    tl.store(STATS + row*5, h)
    tl.store(STATS + row*5+1, tl.exp(selected/HIGH)/z)
    tl.store(STATS + row*5+2, 1./z)
    tl.store(STATS + row*5+3, tl.exp(selected/LOW)/cold_z)
    tl.store(STATS + row*5+4, 1./cold_z)


@triton.jit
def _partial(L, PART, V: tl.constexpr, TILES: tl.constexpr, HIGH, LOW,
             RESET: tl.constexpr, BLOCK: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    col = tile*BLOCK + tl.arange(0, BLOCK)
    raw = tl.load(L + row*V + col, col < V, -float("inf")).to(tl.float32)
    peak = tl.maximum(tl.max(raw, 0), -3.402823e38)
    delta = (raw-peak)/HIGH
    e = tl.exp(delta)
    loc = PART + (row*TILES+tile)*4
    tl.store(loc, peak)
    tl.store(loc+1, tl.sum(e, 0))
    tl.store(loc+2, tl.sum(tl.where(e > 0, e*delta, 0.), 0))
    if RESET:
        tl.store(loc+3, tl.sum(tl.exp((raw-peak)/LOW), 0))


@triton.jit
def _merge(L, IDS, PART, STATS, V: tl.constexpr, TILES: tl.constexpr,
           HIGH, LOW, RESET: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    t = tl.arange(0, BLOCK)
    ptr = PART + (row*TILES + t)*4
    peak = tl.load(ptr, t < TILES, -float("inf"))
    mx = tl.max(peak, 0)
    shift = (peak-mx)/HIGH
    multiplier = tl.exp(shift)
    local_z = tl.load(ptr+1, t < TILES, 0.)
    z = tl.sum(multiplier * local_z, 0)
    weighted = tl.load(ptr+2, t < TILES, 0.)
    h = tl.log(z) - tl.sum(tl.where(multiplier > 0, multiplier * (weighted + local_z*shift), 0.), 0)/z
    token = tl.load(IDS+row)
    selected = tl.load(L + row*V + token, (token >= 0) & (token < V), -float("inf")).to(tl.float32) - mx
    tl.store(STATS + 5*row, h)
    tl.store(STATS + 5*row+1, tl.exp(selected/HIGH)/z)
    tl.store(STATS + 5*row+2, 1./z)
    if RESET:
        cold_z = tl.sum(tl.load(ptr+3, t < TILES, 0.) * tl.exp((peak-mx)/LOW), 0)
        tl.store(STATS + 5*row+3, tl.exp(selected/LOW)/cold_z)
        tl.store(STATS + 5*row+4, 1./cold_z)


@triton.jit
def _commit(STATS, PREV, BOUNDARY, Q, U, RING, COUNTS, SUMS, DFA, PREFIX, TEMP, SPENT,
            K: tl.constexpr, W: tl.constexpr, V: tl.constexpr, STATES: tl.constexpr,
            HIGH, LOW, REF, BETA, RESET: tl.constexpr, BUDGETED: tl.constexpr, LIMIT):
    b = tl.program_id(0)
    seen = tl.load(COUNTS + 2*b)
    step = tl.load(COUNTS + 2*b + 1)
    rolling = tl.load(SUMS + 2*b)
    cumulative = tl.load(SUMS + 2*b + 1)
    delimiter = tl.load(DFA+b)
    length = tl.full((), 0, tl.int32)
    final_temp = HIGH
    if BUDGETED:
        spent = tl.load(SPENT+b)
        cap = tl.load(LIMIT)
    for j in range(K+1):
        row = b*(K+1)+j
        if length == j:
            p = tl.load(STATS + 5*row+1)
            peak = tl.load(STATS + 5*row+2)
            final_temp = HIGH
            if RESET:
                h = tl.load(STATS + 5*row)
                prev = tl.load(PREV + row)
                transition = tl.load(BOUNDARY + delimiter*V + prev,
                                     (prev >= 0) & (prev < V) & (delimiter >= 0) & (delimiter < STATES),
                                     0).to(tl.int32)
                boundary = transition >= STATES
                delimiter = transition % STATES
                step = tl.where(boundary, 0, step) + 1
                cumulative = tl.where(boundary, 0., cumulative) + h
                slot = RING + b*W + seen%W
                rolling += h - tl.load(slot)
                tl.store(slot, h)
                seen += 1
                estimate = tl.where(step <= W, rolling / tl.minimum(W, seen), cumulative / step)
                cold = h < tl.maximum(REF, estimate)
                final_temp = tl.where(cold, LOW, HIGH)
                p = tl.where(cold, tl.load(STATS + 5*row+3), p)
                peak = tl.where(cold, tl.load(STATS + 5*row+4), peak)
            if j < K:
                q = tl.load(Q + b*K+j)
                u = tl.load(U + b*K+j)
                # Multiplication avoids division by tiny sampled draft probabilities.
                allowance = BETA * (1.-peak)
                if BUDGETED:
                    allowance = tl.minimum(allowance.to(tl.float64), tl.maximum(cap-spent, 0.))
                    spent += allowance
                length += (u*q < p + allowance*q).to(tl.int32)
    tl.store(COUNTS + 2*b, seen)
    tl.store(COUNTS + 2*b + 1, step)
    tl.store(SUMS + 2*b, rolling)
    tl.store(SUMS + 2*b + 1, cumulative)
    tl.store(DFA+b, delimiter)
    tl.store(PREFIX + b, length)
    tl.store(TEMP + b, final_temp)
    if BUDGETED:
        tl.store(SPENT+b, spent)


def draw(probabilities, generator):
    # Exponential race samples categorical probabilities without a CPU scalar read.
    noise = torch.empty_like(probabilities).exponential_(generator=generator)
    return (probabilities / noise).argmax(-1)


def verify(logits, prev, proposals, draft_probs, state, boundaries, policy, generator, uniforms=None):
    """Commit through the first rejection/bonus position. Return prefix length and next token.

    logits [B,K+1,V], prev [B,K+1], proposals [B,K], draft_probs [B,K,V].
    The caller supplies draft probabilities from the actual sampling distribution.
    Exact stochastic decoding uses beta=0. Positive beta is deliberately lossy.
    """
    b, rows, v = logits.shape
    k = rows - 1
    if (min(b, rows, v) < 1 or prev.shape != (b, rows) or proposals.shape != (b, k) or draft_probs.shape != (b, k, v)
            or boundaries.ndim not in (1, 2) or boundaries.shape[-1] != v
            or boundaries.numel() == 0
            or (uniforms is not None and uniforms.shape != (b, k))
            or state.ring.shape != (b, policy.window)):
        raise ValueError("incompatible speculative batch shapes")
    inputs = [prev, proposals, draft_probs, boundaries, state.ring, state.counts, state.sums, state.delimiter_state]
    if uniforms is not None:
        inputs.append(uniforms)
    if not logits.is_cuda or any(t.device != logits.device for t in inputs):
        raise ValueError("verification tensors must reside on the same CUDA device")
    if prev.dtype != torch.long or proposals.dtype != torch.long:
        raise TypeError("expected int64 token indices")
    if not logits.is_floating_point() or not draft_probs.is_floating_point():
        raise TypeError("expected floating point logits and draft probabilities")
    boundaries = boundaries.contiguous()
    if k == 0 and not policy.reset:
        scores = logits[:, 0]
        next_token = (scores.argmax(-1) if policy.temperature == 0 else
                      draw((scores.float() / policy.temperature).softmax(-1), generator))
        return torch.zeros_like(next_token), next_token
    batch = torch.arange(b, device=logits.device)
    if policy.temperature == 0:
        winners = logits.argmax(-1)
        length = (proposals == winners[:, :k]).int().cumprod(-1).sum(-1)
        return length, winners[batch, length]
    stats = torch.empty((b*rows, 5), device=logits.device, dtype=torch.float32)
    ids = torch.cat((proposals, prev[:, -1:]), -1).contiguous()
    q = draft_probs.gather(-1, proposals.unsqueeze(-1)).squeeze(-1).contiguous()
    if uniforms is None:
        uniforms = torch.rand((b, k), device=logits.device, generator=generator)
    length = torch.empty(b, device=logits.device, dtype=torch.int32)
    temp = torch.empty(b, device=logits.device)
    budgeted = policy.relaxation_budget is not None and policy.relaxation_budget > 0
    if budgeted and state.budget_value != policy.relaxation_budget:
        state.budget_tensor = state.relaxation_spent.new_tensor(policy.relaxation_budget)
        state.budget_value = policy.relaxation_budget
    with torch.cuda.device(logits.device):
        logits = logits.contiguous()
        block = 2048
        if v <= block:
            _statistics[(b*rows,)](logits, ids, stats, v, k, policy.temperature,
                                   policy.low_temperature, policy.reset, triton.next_power_of_2(v), num_warps=4)
        else:
            tiles = triton.cdiv(v, block)
            part = stats.new_empty((b*rows, tiles, 4))
            _partial[(b*rows, tiles)](logits, part, v, tiles, policy.temperature,
                                      policy.low_temperature, policy.reset, block)
            _merge[(b*rows,)](logits, ids, part, stats, v, tiles, policy.temperature,
                              policy.low_temperature, policy.reset, triton.next_power_of_2(tiles))
        _commit[(b,)](stats, prev.contiguous(), boundaries, q, uniforms.contiguous(), state.ring,
                      state.counts, state.sums, state.delimiter_state, length, temp, state.relaxation_spent,
                      k, policy.window, v,
                      boundaries.numel()//v, policy.temperature,
                      policy.low_temperature, policy.reference_entropy,
                      0. if policy.relaxation_budget == 0 else policy.beta, policy.reset,
                      budgeted, state.budget_tensor if budgeted else state.relaxation_spent)
    target = (logits[batch, length.long()].float() / temp[:, None]).softmax(-1)
    if k:
        draft = draft_probs[batch, length.long().clamp_max(k-1)]
        residual = (target - draft).clamp_min_(0)
        target = torch.where(((length < k) & (residual.sum(-1) > 0))[:, None], residual, target)
    return length, draw(target, generator)
