"""Compare complete stochastic verification rounds at a configurable tensor shape."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from quanta_decode.speculative.coupled import Policy, ReSETState, _commit, draw, verify


def measure_controller(logits, previous, policy, iterations):
    # Time a single request's state/temperature decision using already computed
    # distribution statistics. End-to-end verifier timings also include their computation.
    logits = logits[0, 0].float()
    token = previous[:1, :1].contiguous()
    hot, cold = [(logits/t).softmax(0) for t in (policy.temperature, policy.low_temperature)]
    statistics = torch.stack((-torch.special.xlogy(hot, hot).sum(), hot[token].squeeze(), hot.max(),
                              cold[token].squeeze(), cold.max())).contiguous()
    state = ReSETState(1, policy.window, logits.device)
    bounds = torch.zeros(logits.numel(), dtype=torch.bool, device=logits.device)
    prefix = torch.empty(1, dtype=torch.int32, device=logits.device)
    temp = torch.empty(1, device=logits.device)
    def step():
        _commit[(1,)](statistics, token, bounds, temp, temp, state.ring, state.counts, state.sums,
                      state.delimiter_state, prefix, temp, state.relaxation_spent, 0, policy.window, logits.numel(), 1,
                      policy.temperature, policy.low_temperature, policy.reference_entropy, policy.beta, True,
                      False, state.relaxation_spent)
    step()
    torch.cuda.synchronize()
    begin = perf_counter()
    for _ in range(iterations):
        step()
    torch.cuda.synchronize()
    us = (perf_counter()-begin)*1e6/iterations
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    torch.cuda.synchronize()
    begin = perf_counter()
    for _ in range(iterations):
        graph.replay()
    torch.cuda.synchronize()
    replay_us = (perf_counter()-begin)*1e6/iterations
    return dict(measurement="amortized elapsed wall time with one stream drain after all steps",
                precomputed_distribution_statistics=True, batch=1, iterations=iterations,
                microseconds_per_step=us, static_buffer_cuda_graph_replay_us=replay_us)


def eager(logits, prev, proposals, q, state, boundaries, policy, generator, uniforms):
    b, rows, _ = logits.shape
    k = rows - 1
    batch = torch.arange(b, device=logits.device)
    hot = (logits.float() / policy.temperature).softmax(-1)
    cold = (logits.float() / policy.low_temperature).softmax(-1)
    hs = -torch.special.xlogy(hot, hot).sum(-1)
    seen, count = state.counts.unbind(-1)
    rolling, total = state.sums.unbind(-1)
    prefix = torch.zeros_like(count)
    chosen_temp = torch.full_like(total, policy.temperature)
    for j in range(rows):
        live = prefix == j
        boundary = boundaries[prev[:, j]]
        h = hs[:, j]
        ix = seen.long() % policy.window
        old = state.ring[batch, ix]
        rolling = torch.where(live, rolling + (h-old), rolling)
        state.ring[batch, ix] = torch.where(live, h, old)
        seen = seen + live
        count = torch.where(live, torch.where(boundary, 0, count) + 1, count)
        total = torch.where(live, torch.where(boundary, 0, total) + h, total)
        estimate = torch.where(count <= policy.window, rolling / seen.clamp(1, policy.window), total/count)
        low = h < estimate.clamp_min(policy.reference_entropy)
        chosen_temp = torch.where(live, torch.where(low, policy.low_temperature, policy.temperature), chosen_temp)
        if j < k:
            probs = torch.where(low[:, None], cold[:, j], hot[:, j])
            token = proposals[:, j]
            draft = q[batch, j, token]
            prefix += live & (uniforms[:, j]*draft < probs[batch, token] +
                               policy.beta*(1-probs.amax(-1))*draft)
    state.counts.copy_(torch.stack((seen, count), dim=-1))
    state.sums.copy_(torch.stack((rolling, total), dim=-1))
    target = (logits[batch, prefix.long()].float() / chosen_temp[:, None]).softmax(-1)
    remaining = (target - q[batch, prefix.long().clamp_max(k-1)]).clamp_min(0)
    target = torch.where(((prefix < k) & (remaining.sum(-1) > 0))[:, None], remaining, target)
    return prefix, draw(target, generator)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--draft-length", type=int, default=5)
    p.add_argument("--vocab", type=int, default=151936)
    p.add_argument("--iterations", type=int, default=30)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    b, k, v = args.batch, args.draft_length, args.vocab
    g = torch.Generator(device="cuda").manual_seed(8)
    logits = torch.randn(b, k+1, v, dtype=torch.float16, device="cuda", generator=g)
    q = torch.randn(b, k, v, device="cuda", generator=g).softmax(-1)
    proposals = draw(q, g)
    prev = torch.cat((proposals[:, :1], proposals), -1)
    bounds = torch.zeros(v, dtype=torch.bool, device="cuda")
    policy = Policy(reset=True, beta=.1)
    u = torch.rand(b, k, device="cuda", generator=g)
    report = dict(stimulus="seeded verifier microbenchmark", gpu=torch.cuda.get_device_name(),
                  shape=list(logits.shape), iterations=args.iterations)
    for name, function in (("eager", eager), ("triton", verify)):
        state = ReSETState(b, policy.window, "cuda")
        def run():
            return function(logits, prev, proposals, q, state, bounds, policy, g, u)
        prefix, _ = run()
        if name == "eager":
            expected = prefix.clone()
        else:
            torch.testing.assert_close(prefix, expected)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        live = torch.cuda.memory_allocated()
        events = []
        for _ in range(args.iterations):
            a, z = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            run()
            z.record()
            events.append((a,z))
        torch.cuda.synchronize()
        report[name] = dict(median_us=median(a.elapsed_time(z)*1000 for a,z in events),
                            peak_extra_bytes=torch.cuda.max_memory_allocated()-live)
    report["latency_speedup"] = report["eager"]["median_us"]/report["triton"]["median_us"]
    report["scratch_reduction_fraction"] = 1-report["triton"]["peak_extra_bytes"]/report["eager"]["peak_extra_bytes"]
    report["controller"] = measure_controller(logits, prev, policy, max(1000, args.iterations))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
