"""Turning signals into portfolios, and portfolios into return streams.

The construction is deliberately plain. Every signal is mapped to the same
portfolio shape, so that differences in the results come from the signals and
from the combination rule rather than from bespoke sizing choices.

Portfolio shape
---------------
At each rebalance date the cross-section of a signal is converted to ranks,
demeaned, and rescaled to unit gross exposure. The result is dollar neutral by
construction and has ``sum |w| = 1``, so a "return" is a return on one unit of
gross book value.

Timing
------
A signal observed at rebalance date ``d`` determines the weights held from the
next trading day onward. The single execution lag lives here and nowhere else,
which is what makes the look-ahead test in ``tests/test_no_lookahead.py``
meaningful.

Costs and netting
-----------------
Costs are charged on the traded notional of the combined book, not on the sum of
the individual signal books. When several signals disagree about an asset their
orders net against each other before reaching the market, so charging each
signal separately overstates the true cost. This is the same netting that
systematic managers apply in production, and it is one of the reasons a combined
book can survive costs that would kill its components.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def cross_section_rank(signal: pd.DataFrame, min_names: int = 10) -> pd.DataFrame:
    """Map each row of ``signal`` to ranks in ``[0, 1]``.

    Ranks are used rather than raw values or z-scores because the signals have
    wildly different scales and tail behaviour, and because a rank transform
    makes the portfolio invariant to any monotone rescaling of the signal. Rows
    with fewer than ``min_names`` observations are dropped.
    """
    valid = signal.notna().sum(axis=1)
    ranked = signal.rank(axis=1, pct=True, na_option="keep")
    return ranked.where(valid >= min_names)


def rank_to_weights(ranked: pd.DataFrame) -> pd.DataFrame:
    """Convert cross-sectional ranks to dollar-neutral, unit-gross weights."""
    centred = ranked.sub(ranked.mean(axis=1), axis=0)
    gross = centred.abs().sum(axis=1)
    weights = centred.div(gross.replace(0.0, np.nan), axis=0)
    return weights.fillna(0.0)


def signal_weights(
    signal: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex,
    min_names: int = 10,
) -> pd.DataFrame:
    """Portfolio weights implied by ``signal``, sampled at the rebalance dates."""
    ranked = cross_section_rank(signal.reindex(rebalance_dates), min_names=min_names)
    return rank_to_weights(ranked)


@dataclass
class BacktestResult:
    """Daily output of one backtest."""

    gross: pd.Series  # daily return before costs
    net: pd.Series  # daily return after costs
    cost: pd.Series  # daily cost drag, non-negative
    turnover: pd.Series  # one-way turnover on rebalance days, 0 elsewhere
    weights: pd.DataFrame  # target weights actually held, indexed by rebalance date
    exposure: pd.Series  # gross exposure actually held each day, before any drift

    def summary(self, periods_per_year: int = 252) -> dict[str, float]:
        from nra.stats import performance_summary

        return performance_summary(self.net, periods_per_year=periods_per_year)


def backtest_weights(
    target: pd.DataFrame,
    panel: pd.DataFrame,
    cost_bps: float = 10.0,
    drift: bool = True,
) -> BacktestResult:
    """Run a target-weight portfolio through the return panel.

    Parameters
    ----------
    target
        Weights indexed by rebalance date, columns matching ``panel``. The
        weights dated ``d`` are held from the first trading day after ``d``.
    panel
        Daily asset returns.
    cost_bps
        One-way transaction cost in basis points of traded notional. A round
        trip therefore costs ``2 * cost_bps``.
    drift
        If True, weights drift with realised returns between rebalances, which
        is what an unmanaged book does. If False, weights are held constant,
        which implies continuous rebalancing and understates turnover.

    Notes
    -----
    Returns are arithmetic and additive across assets within a day, which is the
    correct convention for a book measured in units of gross exposure.

    Drifted weights are deliberately NOT rescaled back to unit gross each day.
    Rescaling would be a real trade, and charging nothing for it understates
    turnover by more than half. Gross exposure is therefore allowed to float
    between rebalances and is reset only when the book is actually traded, which
    is what the reported turnover then measures.
    """
    dates = panel.index
    assets = panel.columns
    target = target.reindex(columns=assets).fillna(0.0)
    rebal = target.index[target.index.isin(dates)]
    if len(rebal) == 0:
        raise ValueError("no rebalance date is present in the return panel index")

    positions = np.zeros(len(assets))
    gross = np.zeros(len(dates))
    cost = np.zeros(len(dates))
    turn = np.zeros(len(dates))
    exposure = np.zeros(len(dates))

    rebal_pos = {d: i for i, d in enumerate(rebal)}
    target_values = target.loc[rebal].to_numpy()
    returns = panel.to_numpy()

    pending: np.ndarray | None = None
    cost_rate = cost_bps / 10_000.0

    for t, date in enumerate(dates):
        if pending is not None:
            traded = np.abs(pending - positions).sum()
            turn[t] = 0.5 * traded
            cost[t] = cost_rate * traded
            positions = pending
            pending = None

        row = returns[t]
        active = ~np.isnan(row)
        gross[t] = float(positions[active] @ row[active])
        exposure[t] = float(np.abs(positions).sum())

        if drift and positions.any():
            positions = np.where(active, positions * (1.0 + np.nan_to_num(row)), positions)

        if date in rebal_pos:
            pending = target_values[rebal_pos[date]]

    gross_s = pd.Series(gross, index=dates, name="gross")
    cost_s = pd.Series(cost, index=dates, name="cost")
    return BacktestResult(
        gross=gross_s,
        net=(gross_s - cost_s).rename("net"),
        cost=cost_s,
        turnover=pd.Series(turn, index=dates, name="turnover"),
        weights=target.loc[rebal],
        exposure=pd.Series(exposure, index=dates, name="gross_exposure"),
    )


def build_expert_books(
    signals: dict[str, pd.DataFrame],
    panel: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex,
    cost_bps: float = 10.0,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    """Build one book per signal.

    Returns
    -------
    weights
        Mapping from signal name to its weight matrix, indexed by rebalance date.
    period_gross
        Gross return of each signal book over each holding period, indexed by
        the rebalance date that opened the period. This is what the online
        learner observes as its per-round payoff.
    daily_net
        Daily net return of each signal book, used for standalone diagnostics.
    """
    weights: dict[str, pd.DataFrame] = {}
    period_rows: dict[str, pd.Series] = {}
    daily_rows: dict[str, pd.Series] = {}

    for name, sig in signals.items():
        w = signal_weights(sig, rebalance_dates)
        result = backtest_weights(w, panel, cost_bps=cost_bps)
        weights[name] = w
        daily_rows[name] = result.net
        # A signal that has not finished its warmup has no book at all, and a
        # zero return there would look like a risk-free asset and attract
        # allocation. Availability is therefore taken from the signal itself
        # rather than from whether the resulting book happens to be flat: a
        # signal that is available but constant across the cross-section (the
        # sign of a trailing return, in a period when every industry trended the
        # same way) produces a genuinely flat book that genuinely earns nothing,
        # and that round must not be discarded for all fifteen signals at once.
        available = sig.reindex(rebalance_dates).notna().sum(axis=1) >= 10
        period_rows[name] = _period_returns(result.gross, rebalance_dates).where(available)

    return weights, pd.DataFrame(period_rows), pd.DataFrame(daily_rows)


def _period_returns(daily: pd.Series, rebalance_dates: pd.DatetimeIndex) -> pd.Series:
    """Compound a daily series within each holding period.

    The value stored against rebalance date ``d`` is the return earned from the
    day after ``d`` up to and including the next rebalance date. It is therefore
    the payoff of a decision taken at ``d``, which is the alignment the learner
    requires.
    """
    marks = pd.Series(np.nan, index=daily.index)
    marks.loc[rebalance_dates.intersection(daily.index)] = np.arange(
        len(rebalance_dates.intersection(daily.index))
    )
    bucket = marks.ffill().shift(1)
    grouped = (1.0 + daily).groupby(bucket).prod() - 1.0
    valid = rebalance_dates.intersection(daily.index)
    out = pd.Series(np.nan, index=valid)
    for i, d in enumerate(valid):
        if i in grouped.index:
            out.loc[d] = grouped.loc[i]
    return out


def combine_weights(
    weights: dict[str, pd.DataFrame],
    allocations: pd.DataFrame,
    renormalise: bool = True,
) -> pd.DataFrame:
    """Blend expert books into a single target book.

    ``allocations`` is indexed by rebalance date with one column per expert.

    When ``renormalise`` is set the combined book is rescaled to unit gross
    exposure, so every combination rule is measured at the same gross risk
    budget. Note what that scaling does: a diversified allocation nets its
    component books against each other and therefore starts with a smaller gross
    book, so rescaling it back to one implies more leverage than a concentrated
    allocation needs. The multiplier is reported by :func:`netting_ratio` so the
    difference is visible rather than buried. Both the return and the cost of a
    book scale with its size, so a constant multiplier leaves the Sharpe ratio
    and the break-even cost unchanged; only the variation of the multiplier
    through time has any effect.
    """
    frame = _blend(weights, allocations)
    if renormalise:
        gross = frame.abs().sum(axis=1)
        frame = frame.div(gross.replace(0.0, np.nan), axis=0).fillna(0.0)
    return frame


def _blend(weights: dict[str, pd.DataFrame], allocations: pd.DataFrame) -> pd.DataFrame:
    names = list(allocations.columns)
    idx = allocations.index
    assets = weights[names[0]].columns
    stacked = np.stack(
        [weights[n].reindex(idx).reindex(columns=assets).fillna(0.0).to_numpy() for n in names]
    )
    combined = np.einsum("jta,tj->ta", stacked, allocations.to_numpy())
    return pd.DataFrame(combined, index=idx, columns=assets)


def netting_ratio(weights: dict[str, pd.DataFrame], allocations: pd.DataFrame) -> pd.Series:
    """Gross exposure of the blended book before it is rescaled to one.

    A value of 1.0 means the allocation is concentrated on a single book and
    nothing nets. A value of 0.4 means sixty percent of the component positions
    cancelled against each other, and that rescaling the result to unit gross
    implies a leverage multiplier of 2.5.
    """
    return _blend(weights, allocations).abs().sum(axis=1).rename("pre_netting_gross")


__all__ = [
    "BacktestResult",
    "backtest_weights",
    "build_expert_books",
    "combine_weights",
    "cross_section_rank",
    "rank_to_weights",
    "signal_weights",
]
