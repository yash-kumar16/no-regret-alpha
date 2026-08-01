"""Tests that the pipeline cannot see the future.

Look-ahead bias is the failure mode that invalidates most backtests, and it is
invisible in the output: a leaking pipeline produces a beautiful equity curve and
no error. The only defence is a test that would fail if the leak existed.

Three checks are made.

1.  A signal at date ``t`` is unchanged when every return after ``t`` is
    replaced. If a signal used future data, overwriting the future would move it.
2.  A strategy whose signals are computed on returns shifted one period into the
    future beats the honest version by a large margin. This is a positive
    control: it proves the tests can detect a leak that has been deliberately
    introduced, rather than passing because nothing is being measured.
3.  Portfolio weights formed at a rebalance date earn nothing on that date. The
    execution lag means the first return the book can collect is on the
    following day.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nra import data, portfolio, signals, stats


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    """A twenty-year slice of the universe, shared by every test in this module.

    ``source="auto"`` means the first run on a fresh clone downloads the data and
    populates ``data/raw``; every run after that reads the cache. The data is not
    committed to the repository because it belongs to the Kenneth R. French Data
    Library, so the download is the price of the first ``pytest`` invocation.
    """
    return data.load_universe(start="1990-01-01", end="2010-12-31", source="auto")


def test_signals_ignore_future_returns(panel: pd.DataFrame) -> None:
    """Perturbing the future must not change any signal value in the past."""
    cut = panel.index[len(panel) // 2]
    corrupted = panel.copy()
    rng = np.random.default_rng(0)
    future = corrupted.index > cut
    corrupted.loc[future] = rng.normal(0.0, 0.05, size=corrupted.loc[future].shape)

    honest = signals.build_signals(panel)
    tampered = signals.build_signals(corrupted)

    for name in honest:
        a = honest[name].loc[:cut]
        b = tampered[name].loc[:cut]
        both = a.notna() & b.notna()
        assert both.to_numpy().any(), f"{name} produced no comparable values"
        diff = (a - b).abs().where(both).max().max()
        assert diff < 1e-12, f"signal {name} changed by {diff:.3g} when the future was altered"


def test_positive_control_detects_a_planted_leak(panel: pd.DataFrame) -> None:
    """A deliberately leaking pipeline must look absurdly good.

    This is a positive control on the harness itself. The planted signal is next
    month's realised return, which no honest signal could ever be. If the
    backtester failed to reward it, the backtester would not be measuring
    anything, and every other result in the repository would be worthless.

    A second, subtler control shifts the return panel back by one month before
    computing momentum, so the signal dated ``t`` is built from data through
    ``t + 21``. That leak is the kind a careless ``shift`` introduces.
    """
    rebal = data.rebalance_dates(panel.index, "M")

    def sharpe_of(sig: pd.DataFrame) -> float:
        weights = portfolio.signal_weights(sig, rebal)
        return stats.sharpe(portfolio.backtest_weights(weights, panel, cost_bps=0.0).gross)

    honest = sharpe_of(signals.mom_12_1(panel))
    assert 0.0 < honest < 1.5, f"the honest benchmark is implausible at {honest:.3f}"

    def forward(days: int) -> pd.DataFrame:
        return signals._log1p(panel).rolling(days).sum().shift(-days)

    month_ahead = sharpe_of(forward(21))
    week_ahead = sharpe_of(forward(5))

    assert month_ahead > 5.0, (
        f"the backtester did not reward knowing next month's return (Sharpe {month_ahead:.2f})"
    )
    assert week_ahead > honest + 1.0, (
        f"a one-week look-ahead was not detected (Sharpe {week_ahead:.2f} against {honest:.2f})"
    )
    assert month_ahead > week_ahead, (
        "knowing the whole holding period should beat knowing only its first week, "
        f"but the Sharpes were {month_ahead:.2f} and {week_ahead:.2f}"
    )


def test_extra_lag_only_ever_hurts(panel: pd.DataFrame) -> None:
    """Delaying a working signal must not improve it.

    A pipeline that scores better with stale data is usually one whose timing is
    reversed somewhere, which is look-ahead bias wearing a disguise.
    """
    rebal = data.rebalance_dates(panel.index, "M")

    def sharpe_of(sig: pd.DataFrame) -> float:
        weights = portfolio.signal_weights(sig, rebal)
        return stats.sharpe(portfolio.backtest_weights(weights, panel, cost_bps=0.0).gross)

    base = signals.mom_12_1(panel)
    fresh = sharpe_of(base)
    stale = sharpe_of(base.shift(63))
    assert stale < fresh + 0.2, (
        f"a signal delayed by three months scored {stale:.3f} against {fresh:.3f} when fresh"
    )


def test_execution_lag_is_one_period(panel: pd.DataFrame) -> None:
    """The book must earn nothing on the day its weights are set."""
    rebal = data.rebalance_dates(panel.index, "M")
    target = pd.DataFrame(0.0, index=rebal, columns=panel.columns)
    target.iloc[:, 0] = 0.5
    target.iloc[:, 1] = -0.5

    result = portfolio.backtest_weights(target, panel, cost_bps=0.0)
    first = rebal[0]
    assert abs(result.gross.loc[first]) < 1e-15, "the book earned a return on its own formation date"

    following = panel.index[panel.index.get_loc(first) + 1]
    expected = 0.5 * panel.iloc[:, 0].loc[following] - 0.5 * panel.iloc[:, 1].loc[following]
    assert abs(result.gross.loc[following] - expected) < 1e-12


@pytest.mark.parametrize("factory", [
    lambda: __import__("nra.learners", fromlist=["x"]).Hedge(6, eta=5.0),
    lambda: __import__("nra.learners", fromlist=["x"]).AdaHedge(6),
    lambda: __import__("nra.learners", fromlist=["x"]).FixedShare(6, eta=5.0, alpha=0.02),
    lambda: __import__("nra.learners", fromlist=["x"]).OnlineGradientDescent(6, grad_bound=0.1),
    lambda: __import__("nra.learners", fromlist=["x"]).FollowTheLeader(6),
    lambda: __import__("nra.baselines", fromlist=["x"]).RollingMean(6, 24),
    lambda: __import__("nra.baselines", fromlist=["x"]).RollingSharpe(6, 24),
    lambda: __import__("nra.baselines", fromlist=["x"]).RollingTopK(6, 24, k=2),
    lambda: __import__("nra.baselines", fromlist=["x"]).RollingMeanVariance(6, 24),
], ids=["hedge", "adahedge", "fixedshare", "ogd", "ftl", "roll_mean", "roll_sharpe",
        "roll_topk", "roll_mv"])
def test_every_rule_allocates_before_it_sees_the_round(factory) -> None:
    """Round ``t``'s allocation must not depend on round ``t``'s losses.

    Both halves of this assertion matter. The first catches a rule that peeks.
    The second catches a rule that has silently stopped learning, which would
    otherwise pass the first half trivially.
    """
    rng = np.random.default_rng(7)
    losses = rng.normal(0.0, 0.02, size=(200, 6))

    base = factory().run(losses)
    altered = losses.copy()
    # The perturbation is deliberately large and one-sided so that it changes the
    # cumulative leader outright. A gentle perturbation would leave a rule such
    # as follow-the-leader unmoved for reasons that have nothing to do with
    # causality, and the second assertion below would fail spuriously.
    altered[100] = np.array([-5.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    moved = factory().run(altered)

    assert np.allclose(base[:101], moved[:101], atol=1e-12), (
        "changing the losses of round 100 changed an allocation at or before round 100"
    )
    assert not np.allclose(base[101:], moved[101:], atol=1e-12), (
        "changing the losses of round 100 had no effect afterwards, so nothing is being learned"
    )


def test_end_to_end_pipeline_is_causal(panel: pd.DataFrame) -> None:
    """Perturb one holding period's returns and check nothing earlier moves.

    This is the only test that covers the whole chain at once: returns feed
    signals, signals feed weights, weights feed the books, the books feed the
    learner, and the learner feeds the combined portfolio. A leak anywhere in
    that chain shows up here even if each component passes on its own.
    """
    from nra import learners
    from nra import portfolio as pf

    rebal = data.rebalance_dates(panel.index, "M")
    cut = len(rebal) // 2

    def allocations_for(source: pd.DataFrame) -> np.ndarray:
        sigs = signals.build_signals(source, ("mom_12_1", "rev_1m", "lowvol", "maxret"))
        _, period, _ = pf.build_expert_books(sigs, source, rebal, cost_bps=5.0)
        losses = -period.dropna(how="any").to_numpy()
        return learners.AdaHedge(losses.shape[1]).run(losses), losses.shape[0]

    base, n_base = allocations_for(panel)

    tampered = panel.copy()
    window = (tampered.index > rebal[cut]) & (tampered.index <= rebal[cut + 1])
    rng = np.random.default_rng(31)
    tampered.loc[window] = rng.normal(0.0, 0.06, size=tampered.loc[window].shape)
    moved, n_moved = allocations_for(tampered)

    assert n_base == n_moved, "the perturbation changed the number of usable rounds"
    offset = n_base - len(rebal) + cut  # index of the perturbed round in the loss matrix
    assert np.allclose(base[: offset + 1], moved[: offset + 1], atol=1e-12), (
        "an allocation at or before the perturbed holding period changed"
    )
    assert not np.allclose(base[offset + 1 :], moved[offset + 1 :], atol=1e-12), (
        "the perturbation never propagated, so the test is not measuring anything"
    )
