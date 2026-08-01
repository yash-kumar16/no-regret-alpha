"""Tests for the online learning algorithms.

The value of these algorithms is a theorem, so the tests check the theorem
rather than a golden output. The central one verifies that Hedge with the
horizon-tuned learning rate satisfies its regret bound on an adversarially
constructed loss sequence, which is where a buggy implementation would break
even though it looked fine on well-behaved data.
"""

from __future__ import annotations

import numpy as np
import pytest

from nra.learners import (
    AdaHedge,
    FixedShare,
    FollowTheLeader,
    Hedge,
    OnlineGradientDescent,
    Uniform,
    best_fixed_expert,
    best_k_shift_sequence,
    project_simplex,
)

RNG = np.random.default_rng(11)


def _regret(allocations: np.ndarray, losses: np.ndarray) -> float:
    realised = np.einsum("tj,tj->t", allocations, losses).sum()
    _, best = best_fixed_expert(losses)
    return float(realised - best)


# --------------------------------------------------------------------------
# invariants that must hold for every learner
# --------------------------------------------------------------------------


def _all_learners(n: int, T: int):
    eta = Hedge.theoretical_eta(n, T, 1.0)
    return [
        Uniform(n),
        FollowTheLeader(n),
        Hedge(n, eta=eta),
        AdaHedge(n),
        FixedShare(n, eta=eta, alpha=0.02),
        OnlineGradientDescent(n, grad_bound=1.0),
    ]


@pytest.mark.parametrize("n,T", [(3, 50), (15, 400)])
def test_allocations_stay_in_the_simplex(n: int, T: int) -> None:
    losses = RNG.uniform(0.0, 1.0, size=(T, n))
    for learner in _all_learners(n, T):
        alloc = learner.run(losses)
        assert alloc.shape == (T, n)
        assert np.all(alloc >= -1e-12), f"{learner.name} produced a negative allocation"
        assert np.allclose(alloc.sum(axis=1), 1.0, atol=1e-9), (
            f"{learner.name} allocations do not sum to one"
        )


def test_project_simplex_matches_a_brute_force_solution() -> None:
    for _ in range(200):
        v = RNG.normal(0.0, 2.0, size=6)
        p = project_simplex(v)
        assert abs(p.sum() - 1.0) < 1e-10
        assert np.all(p >= -1e-12)
        # The projection minimises squared distance, so no simplex point is closer.
        for _ in range(50):
            q = RNG.dirichlet(np.ones(6))
            assert np.sum((v - p) ** 2) <= np.sum((v - q) ** 2) + 1e-9


# --------------------------------------------------------------------------
# the regret bound
# --------------------------------------------------------------------------


@pytest.mark.parametrize("n", [2, 5, 20])
def test_hedge_meets_its_regret_bound_on_random_losses(n: int) -> None:
    T = 1000
    losses = RNG.uniform(0.0, 1.0, size=(T, n))
    eta = Hedge.theoretical_eta(n, T, 1.0)
    alloc = Hedge(n, eta=eta).run(losses)
    bound = Hedge.regret_bound(n, T, 1.0)
    assert _regret(alloc, losses) <= bound + 1e-9


def test_hedge_meets_its_regret_bound_against_an_adversary() -> None:
    """The adversary always punishes whichever expert currently looks best.

    This is the sequence that defeats follow the leader, so it is the sharpest
    available check that the multiplicative weights update is correct.
    """
    n, T = 4, 2000
    eta = Hedge.theoretical_eta(n, T, 1.0)
    learner = Hedge(n, eta=eta)
    cumulative = np.zeros(n)
    allocations = np.zeros((T, n))
    losses = np.zeros((T, n))
    for t in range(T):
        a = learner.predict()
        leader = int(np.argmin(cumulative))
        l = np.zeros(n)
        l[leader] = 1.0
        allocations[t] = a
        losses[t] = l
        cumulative += l
        learner.update(l)
    assert _regret(allocations, losses) <= Hedge.regret_bound(n, T, 1.0) + 1e-9


def test_follow_the_leader_has_much_larger_regret_than_hedge_against_that_adversary() -> None:
    """Follow the leader is meant to fail here. If it does not, the adversary is broken."""
    n, T = 4, 2000
    ftl = FollowTheLeader(n)
    cumulative = np.zeros(n)
    alloc = np.zeros((T, n))
    losses = np.zeros((T, n))
    for t in range(T):
        a = ftl.predict()
        leader = int(np.argmin(cumulative))
        l = np.zeros(n)
        l[leader] = 1.0
        alloc[t] = a
        losses[t] = l
        cumulative += l
        ftl.update(l)
    assert _regret(alloc, losses) > 3.0 * Hedge.regret_bound(n, T, 1.0)


def test_adahedge_is_scale_free() -> None:
    """Rescaling every loss by a constant must not change AdaHedge's allocations.

    This is the property that removes the learning rate from the algorithm, and
    it is the reason AdaHedge is the headline learner in the study.
    """
    n, T = 8, 500
    losses = RNG.normal(0.0, 1.0, size=(T, n))
    a = AdaHedge(n).run(losses)
    b = AdaHedge(n).run(losses * 137.0)
    assert np.allclose(a, b, atol=1e-8)


def test_adahedge_regret_grows_sublinearly() -> None:
    n = 10
    losses = RNG.uniform(0.0, 1.0, size=(4000, n))
    r_short = _regret(AdaHedge(n).run(losses[:500]), losses[:500])
    r_long = _regret(AdaHedge(n).run(losses), losses)
    assert r_long < 8.0 * r_short, "regret is growing too fast to be sublinear"


def test_fixed_share_keeps_every_weight_off_zero() -> None:
    """The uniform share is what allows recovery after a signal stops working."""
    n, T = 6, 1000
    losses = np.zeros((T, n))
    losses[:, 1:] = 1.0  # expert 0 is perfect for the whole sample
    alloc = FixedShare(n, eta=50.0, alpha=0.05).run(losses)
    assert alloc[-1].min() > 1e-4, "a weight collapsed to zero despite the fixed share"


def test_fixed_share_tracks_a_switching_environment_better_than_hedge() -> None:
    """Construct a sequence where the best expert changes, then compare."""
    n, T = 5, 3000
    losses = np.ones((T, n))
    segment = T // 6
    for s in range(6):
        winner = s % n
        losses[s * segment : (s + 1) * segment, winner] = 0.0
    eta = 2.0
    fs = _regret(FixedShare(n, eta=eta, alpha=0.02).run(losses), losses)
    hedge = _regret(Hedge(n, eta=eta).run(losses), losses)
    shift_path, shift_loss = best_k_shift_sequence(losses, 5)
    fs_alloc = FixedShare(n, eta=eta, alpha=0.02).run(losses)
    fs_track = float(np.einsum("tj,tj->t", fs_alloc, losses).sum() - shift_loss)
    hedge_track = float(np.einsum("tj,tj->t", Hedge(n, eta=eta).run(losses), losses).sum() - shift_loss)
    assert fs_track < hedge_track, (
        f"fixed share tracking regret {fs_track:.1f} did not beat hedge {hedge_track:.1f}"
    )
    assert fs <= hedge + 1e-9 or fs_track < hedge_track


# --------------------------------------------------------------------------
# the hindsight comparators
# --------------------------------------------------------------------------


def test_k_shift_with_zero_switches_equals_the_best_fixed_expert() -> None:
    losses = RNG.normal(0.0, 1.0, size=(300, 7))
    path, total = best_k_shift_sequence(losses, 0)
    assert len(set(path.tolist())) == 1
    idx, best = best_fixed_expert(losses)
    assert path[0] == idx
    assert abs(total - best) < 1e-9


def test_k_shift_is_monotone_in_the_switch_budget() -> None:
    losses = RNG.normal(0.0, 1.0, size=(400, 6))
    totals = [best_k_shift_sequence(losses, k)[1] for k in range(0, 12, 2)]
    assert all(b <= a + 1e-9 for a, b in zip(totals, totals[1:], strict=False)), (
        "more switches made the comparator worse"
    )


def test_k_shift_matches_brute_force_on_a_tiny_problem() -> None:
    """Check the dynamic programme against exhaustive enumeration."""
    from itertools import product

    losses = RNG.normal(0.0, 1.0, size=(8, 3))
    for k in (0, 1, 2, 3):
        _, dp_total = best_k_shift_sequence(losses, k)
        best = np.inf
        for path in product(range(3), repeat=8):
            switches = sum(1 for a, b in zip(path, path[1:], strict=False) if a != b)
            if switches > k:
                continue
            total = sum(losses[t, j] for t, j in enumerate(path))
            best = min(best, total)
        assert abs(dp_total - best) < 1e-9, f"dynamic programme disagreed with brute force at k={k}"


def test_k_shift_uses_no_more_switches_than_allowed() -> None:
    losses = RNG.normal(0.0, 1.0, size=(500, 8))
    for k in (0, 3, 10):
        path, _ = best_k_shift_sequence(losses, k)
        assert int((np.diff(path) != 0).sum()) <= k
