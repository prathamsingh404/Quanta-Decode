import pytest
import torch

from quanta_decode.speculative.coupled import Policy, ReSETState, verify

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA GPU")


def test_relaxation_budget_is_per_request_and_survives_rollback():
    policy = Policy(temperature=1., beta=1., relaxation_budget=.3)
    rng = torch.Generator(device="cuda").manual_seed(23)
    state = ReSETState(2, policy.window, "cuda")
    logits = torch.tensor([.8, .2], device="cuda").log().expand(2, 3, 2).contiguous()
    prev = torch.ones(2, 3, device="cuda", dtype=torch.long)
    q = torch.tensor([.25, .75], device="cuda").expand(2, 2, 2)
    bounds = torch.zeros(2, device="cuda", dtype=torch.bool)
    def step(uniforms):
        return verify(logits, prev, prev[:, 1:], q, state, bounds, policy, rng,
                      torch.tensor(uniforms, device="cuda"))[0].tolist()
    # Exact threshold is 0.2/0.75. First request spends 0.2 before rejecting.
    # Second request spends 0.2 + 0.1 across two attempts.
    assert step([[.9, .0], [.4, .35]]) == [0, 2]
    assert state.relaxation_spent.tolist() == pytest.approx([.2, .3])
    assert step([[.32, .32], [.32, .32]]) == [1, 0]
    assert state.relaxation_spent.tolist() == [.3, .3]


def test_exact_sampling_distribution_and_prefix():
    b = 50000
    rng = torch.Generator(device="cuda").manual_seed(120)
    target = torch.tensor([.75, .20, .05], device="cuda")
    q = torch.tensor([.2, .3, .5], device="cuda")
    logits = target.log().expand(b, 2, 3).contiguous()
    candidate = torch.multinomial(q, b, replacement=True, generator=rng)[:, None]
    uniforms = torch.rand(b, 1, device="cuda", generator=rng)
    boundary = torch.zeros(3, dtype=torch.bool, device="cuda")
    policy = Policy(temperature=1.)
    expected = uniforms[:, 0] < (target[candidate[:, 0]] / q[candidate[:, 0]])
    prefix, recovery = verify(logits, torch.zeros(b, 2, device="cuda", dtype=torch.long),
                              candidate, q.expand(b, 1, 3), ReSETState(b, policy.window, "cuda"),
                              boundary, policy, rng, uniforms)
    assert torch.equal(prefix.bool(), expected)
    first = torch.where(prefix.bool(), candidate[:, 0], recovery)
    observed = torch.bincount(first, minlength=3)
    chi2 = ((observed - b*target).square() / (b*target)).sum().item()
    assert chi2 < 9.21  # 99th percentile, two degrees of freedom


def test_state_commits_only_through_the_rejection():
    policy = Policy(temperature=1., low_temperature=.25, reset=True, window=3)
    rng = torch.Generator(device="cuda").manual_seed(74)
    state = ReSETState(1, 3, "cuda")
    boundary = torch.tensor([False, False, True], device="cuda")
    prev = torch.tensor([[0, 2, 1, 1]], device="cuda")
    logits = torch.tensor([[[0., 0., 0.], [0., 1., 4.], [3., 1., 1.], [0., 1., 2.]]], device="cuda")
    proposals = torch.tensor([[2, 1, 1]], device="cuda")
    q = torch.full((1, 3, 3), 1/3, device="cuda")
    length, _ = verify(logits, prev, proposals, q, state, boundary, policy, rng,
                       torch.tensor([[0., .99, .99]], device="cuda"))
    assert length.item() == 1
    assert state.counts.tolist() == [[2, 1]]
    entropy = torch.distributions.Categorical(logits=logits[0, :2]).entropy()
    torch.testing.assert_close(state.sums[0], torch.stack((entropy.sum(), entropy[1])))


def test_entropy_window_across_multiple_boundaries():
    policy = Policy(temperature=1., low_temperature=.25, reset=True, window=16)
    rng = torch.Generator(device="cuda").manual_seed(14)
    state = ReSETState(1, 16, "cuda")
    boundary = torch.tensor([False, True], device="cuda")
    logits = torch.randn(1, 200, 2, device="cuda", generator=rng)
    prev = torch.zeros(1, 200, device="cuda", dtype=torch.long)
    prev[0, [7, 63, 99, 173]] = 1
    q = torch.full((1, 199, 2), .5, device="cuda")
    prefix, _ = verify(logits, prev, prev[:, 1:], q, state, boundary, policy, rng,
                       torch.zeros(1, 199, device="cuda"))
    assert prefix.item() == 199
    ent = torch.distributions.Categorical(logits=logits[0]).entropy()
    assert state.counts.tolist() == [[200, 27]]
    torch.testing.assert_close(state.sums[0], torch.stack((ent[-16:].sum(), ent[173:].sum())), atol=1e-5, rtol=1e-6)


def test_split_delimiter_survives_verification_rounds():
    from quanta_decode.generate import delimiter_transitions

    bounds = delimiter_transitions(["hello", "\n", "rest"], ["\n\n"], "cuda")
    p = Policy(reset=True, window=3)
    state = ReSETState(1, p.window, "cuda")
    rng = torch.Generator(device="cuda").manual_seed(2)
    for previous in ([0, 1], [1, 2]):
        prev = torch.tensor([previous], device="cuda")
        verify(torch.zeros(1, 2, 3, device="cuda"), prev, prev[:, 1:],
               torch.full((1, 1, 3), 1/3, device="cuda"), state, bounds, p, rng,
               torch.zeros(1, 1, device="cuda"))
    assert state.counts.tolist() == [[4, 2]]


def test_step_entropy_matches_scalar_history_at_every_position():
    import math
    policy = Policy(reset=True, window=16, temperature=.8)
    rng = torch.Generator(device="cuda").manual_seed(37)
    rows = torch.randn(200, 7, device="cuda", generator=rng)
    state = ReSETState(1, policy.window, "cuda")
    bounds = torch.arange(7, device="cuda") == 1
    probabilities = (rows.double() / policy.temperature).softmax(-1).cpu().tolist()
    expected, actual, history, step = [], [], [], []
    for i, probability in enumerate(probabilities):
        delimiter = i in (7, 45, 130, 189)
        if delimiter:
            step = []
        entropy = -sum(p*math.log(p) for p in probability)
        history.append(entropy)
        step.append(entropy)
        track = history[-policy.window:] if len(step) <= policy.window else step
        expected.append(sum(track)/len(track))
        prev = torch.full((1, 1), int(delimiter), device="cuda", dtype=torch.long)
        verify(rows[i].view(1, 1, -1), prev, prev[:, :0], rows.new_empty(1, 0, 7),
               state, bounds, policy, rng)
        seen, count = state.counts[0].unbind()
        rolling, cumulative = state.sums[0].unbind()
        actual.append(torch.where(count <= policy.window, rolling / seen.clamp_max(policy.window),
                                  cumulative / count))
    torch.testing.assert_close(torch.stack(actual).cpu(), torch.tensor(expected), rtol=0, atol=1e-6)
