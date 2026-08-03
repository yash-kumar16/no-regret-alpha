"""The experiment: build signals, combine them online, evaluate honestly.

Sample protocol
---------------
The sample is split once, at a date fixed before any result was looked at.

* Development sample, 1968-07 to 1999-12. Every discretionary choice is made
  here: rebalance frequency, cost assumption, learning-rate calibration, the
  window length of the fitted baselines.
* Holdout, 2000-01 to 2025-03. Evaluated once, with every choice frozen.

The split matters more than usual in this study, because the online learners are
close to parameter free and would otherwise invite the objection that the
comparison was arranged after the fact.

Signal directions are taken from the published literature and are never flipped
to fit this universe. Several of the fifteen signals lose money here. Leaving
them in is the point: a combination rule that only works once the losers have
been removed by hand has been fitted by the researcher, not by the algorithm.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from nra import baselines, data, learners, portfolio, regret, signals, stats

logger = logging.getLogger(__name__)

DEV_START = "1968-07-01"
DEV_END = "1999-12-31"
HOLDOUT_START = "2000-01-01"
HOLDOUT_END = "2026-04-30"  # matches the README's stated window; rerun run_study.py to regenerate results/


@dataclass
class StudyConfig:
    universe: str = "industry48_daily"
    start: str = "1963-07-01"
    end: str | None = None
    rebalance: Literal["W", "M", "Q"] = "M"
    cost_bps: float = 10.0
    learner_loss: Literal["gross", "net"] = "gross"
    baseline_window: int = 36
    k_shift: int = 20
    signal_names: tuple[str, ...] | None = None
    seed: int = 0

    @property
    def periods_per_year(self) -> int:
        return {"W": 52, "M": 12, "Q": 4}[self.rebalance]


@dataclass
class StudyData:
    panel: pd.DataFrame
    signals: dict[str, pd.DataFrame]
    weights: dict[str, pd.DataFrame]
    period_returns: pd.DataFrame
    daily_signal_net: pd.DataFrame
    rebalance_dates: pd.DatetimeIndex
    config: StudyConfig
    losses: np.ndarray = field(init=False)
    loss_index: pd.DatetimeIndex = field(init=False)
    expert_names: list[str] = field(init=False)

    def __post_init__(self) -> None:
        self.losses, self.loss_index, self.expert_names = regret.loss_matrix(self.period_returns)


def prepare(config: StudyConfig) -> StudyData:
    """Load data, build signals, and build one book per signal."""
    panel = data.load_universe(config.universe, start=config.start, end=config.end)
    sigs = signals.build_signals(panel, config.signal_names)
    rebal = data.rebalance_dates(panel.index, config.rebalance)
    weights, period_gross, daily_net = portfolio.build_expert_books(
        sigs, panel, rebal, cost_bps=config.cost_bps
    )
    if config.learner_loss == "net":
        period_used = _period_net(daily_net, rebal, period_gross)
    else:
        period_used = period_gross
    logger.info(
        "prepared %d signals, %d rebalances, %d complete rounds",
        len(sigs),
        len(rebal),
        int(period_used.dropna(how="any").shape[0]),
    )
    return StudyData(
        panel=panel,
        signals=sigs,
        weights=weights,
        period_returns=period_used,
        daily_signal_net=daily_net,
        rebalance_dates=rebal,
        config=config,
    )


def _period_net(daily_net: pd.DataFrame, rebal: pd.DatetimeIndex, template: pd.DataFrame) -> pd.DataFrame:
    out = {}
    for col in daily_net.columns:
        out[col] = portfolio._period_returns(daily_net[col], rebal)
    frame = pd.DataFrame(out)
    return frame.where(template.notna())


def build_learners(study: StudyData, calibration: slice | None = None) -> dict[str, learners.OnlineLearner]:
    """Instantiate learners and fitted baselines.

    The Hedge learning rate needs a loss range and a horizon. Both are taken from
    the development sample only, so the holdout never informs a hyperparameter.
    AdaHedge needs neither and is the headline online learner for that reason.
    """
    losses = study.losses
    index = study.loss_index
    if calibration is None:
        mask = (index >= DEV_START) & (index <= DEV_END)
    else:
        mask = np.zeros(len(index), dtype=bool)
        mask[index.slice_indexer(calibration.start, calibration.stop)] = True
    dev_losses = losses[mask]
    if dev_losses.size == 0:
        dev_losses = losses

    loss_range = float(np.percentile(dev_losses, 99.5) - np.percentile(dev_losses, 0.5))
    horizon = int(mask.sum()) or losses.shape[0]
    n = losses.shape[1]

    logger.info("calibrated on %d dev rounds, loss range %.4f", horizon, loss_range)
    out = learners.default_learners(n, horizon, loss_range)
    out.update(baselines.default_baselines(n, study.config.baseline_window))
    return out


@dataclass
class LearnerRun:
    name: str
    allocations: pd.DataFrame
    combined_weights: pd.DataFrame
    backtest: portfolio.BacktestResult
    diagnostics: regret.RegretDiagnostics


def run_all(study: StudyData, k_shift_path: np.ndarray | None = None) -> dict[str, LearnerRun]:
    """Run every learner over the full sample and backtest the combined book."""
    losses = study.losses
    index = study.loss_index
    names = study.expert_names

    if k_shift_path is None:
        k_shift_path, _ = learners.best_k_shift_sequence(losses, study.config.k_shift)

    dev_mask = (index >= DEV_START) & (index <= DEV_END)
    dev_losses = losses[dev_mask] if dev_mask.any() else losses
    loss_range = float(np.percentile(dev_losses, 99.5) - np.percentile(dev_losses, 0.5))

    runs: dict[str, LearnerRun] = {}
    for name, learner in build_learners(study).items():
        alloc = learner.run(losses)
        alloc_frame = pd.DataFrame(alloc, index=index, columns=names)
        combined = portfolio.combine_weights(study.weights, alloc_frame)
        result = portfolio.backtest_weights(combined, study.panel, cost_bps=study.config.cost_bps)
        diag = regret.diagnose(
            name,
            alloc,
            losses,
            index,
            k_shift=study.config.k_shift,
            loss_range=loss_range,
            k_shift_path=k_shift_path,
        )
        runs[name] = LearnerRun(name, alloc_frame, combined, result, diag)
        logger.info("ran %s", name)
    return runs


def add_reference_books(study: StudyData, runs: dict[str, LearnerRun]) -> dict[str, LearnerRun]:
    """Add hindsight comparators as if they were learners.

    ``oracle_fixed`` puts all weight on the signal that turns out to be best over
    the whole sample. ``oracle_shift`` follows the best sequence of signals with
    at most ``k`` switches. Neither is implementable. They are reported because a
    regret number is meaningless without the comparator it is measured against
    also appearing as a Sharpe ratio.
    """
    losses = study.losses
    index = study.loss_index
    names = study.expert_names
    n = len(names)

    idx_best, _ = learners.best_fixed_expert(losses)
    fixed_alloc = np.zeros((len(index), n))
    fixed_alloc[:, idx_best] = 1.0

    shift_path, _ = learners.best_k_shift_sequence(losses, study.config.k_shift)
    shift_alloc = np.zeros((len(index), n))
    shift_alloc[np.arange(len(index)), shift_path] = 1.0

    # The benchmark that matters most. Every learner in this study concentrates
    # on the momentum family, so the question an interviewer will ask first is
    # whether the learning did anything that simply holding that family would
    # not. The family is defined by the published taxonomy in nra.signals, not by
    # anything the learners chose, so it uses no information from the data.
    from nra.signals import SPEC_BY_NAME

    family_alloc = np.zeros((len(index), n))
    momentum = [i for i, name in enumerate(names) if SPEC_BY_NAME[name].family == "momentum"]
    family_alloc[:, momentum] = 1.0 / len(momentum)

    single_alloc = np.zeros((len(index), n))
    single_alloc[:, names.index("mom_12_1")] = 1.0

    extras = (
        ("mom_family", family_alloc),
        ("mom_12_1_only", single_alloc),
        ("oracle_fixed", fixed_alloc),
        ("oracle_shift", shift_alloc),
    )
    for label, alloc in extras:
        frame = pd.DataFrame(alloc, index=index, columns=names)
        combined = portfolio.combine_weights(study.weights, frame)
        result = portfolio.backtest_weights(combined, study.panel, cost_bps=study.config.cost_bps)
        diag = regret.diagnose(label, alloc, losses, index, k_shift=study.config.k_shift,
                               k_shift_path=shift_path)
        runs[label] = LearnerRun(label, frame, combined, result, diag)
    return runs


# --------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------


def window_slice(series: pd.Series, start: str, end: str) -> pd.Series:
    return series.loc[start:end].dropna()


def evaluate(
    runs: dict[str, LearnerRun],
    study: StudyData,
    factors: pd.DataFrame,
    window: tuple[str, str],
    label: str,
) -> pd.DataFrame:
    """Performance and factor-adjusted alpha for every learner over one window."""
    start, end = window
    factor_cols = [c for c in factors.columns if c != "RF"]
    rows = []
    for name, run in runs.items():
        net = window_slice(run.backtest.net, start, end)
        gross = window_slice(run.backtest.gross, start, end)
        if net.empty:
            continue
        row: dict[str, object] = {"learner": name, "window": label}
        row.update(stats.performance_summary(net))
        row["gross_sharpe"] = stats.sharpe(gross)
        row["ann_turnover"] = float(
            window_slice(run.backtest.turnover, start, end).sum()
            / max((net.index[-1] - net.index[0]).days / 365.25, 1e-9)
        )
        row["mean_gross_exposure"] = float(window_slice(run.backtest.exposure, start, end).mean())
        row["pre_netting_gross"] = float(
            portfolio.netting_ratio(study.weights, run.allocations).loc[start:end].mean()
        )

        aligned = factors.reindex(net.index)[factor_cols].dropna()
        row["ff_coverage"] = len(aligned) / len(net)
        if len(aligned) > 250:
            if row["ff_coverage"] < 0.95:
                logger.warning(
                    "factor data covers only %.1f%% of the %s window (%s to %s); "
                    "every alpha reported for this window is measured on that subset only",
                    100 * row["ff_coverage"], label,
                    aligned.index.min().date(), aligned.index.max().date(),
                )
            row["ff_start"] = str(aligned.index.min().date())
            row["ff_end"] = str(aligned.index.max().date())
            row.update(
                {
                    f"ff_{k}": v
                    for k, v in stats.factor_alpha(net.reindex(aligned.index), aligned).items()
                }
            )
        rows.append(row)
    return pd.DataFrame(rows).set_index("learner")


def regret_table(runs: dict[str, LearnerRun]) -> pd.DataFrame:
    return pd.DataFrame([r.diagnostics.final() for r in runs.values()]).set_index("learner")


def cost_curve(
    runs: dict[str, LearnerRun],
    study: StudyData,
    window: tuple[str, str],
    cost_grid: tuple[float, ...] = (0.0, 2.5, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 65.0, 80.0),
) -> pd.DataFrame:
    """Net Sharpe as a function of the assumed one-way cost.

    The number that matters is the break-even cost, the level at which the
    strategy stops paying. Quoting a Sharpe at one cost assumption hides how
    close that assumption sits to the cliff.
    """
    start, end = window
    rows = []
    for name, run in runs.items():
        for bps in cost_grid:
            result = portfolio.backtest_weights(run.combined_weights, study.panel, cost_bps=bps)
            net = window_slice(result.net, start, end)
            if net.empty:
                continue
            rows.append({"learner": name, "cost_bps": bps, "sharpe": stats.sharpe(net)})
    return pd.DataFrame(rows).pivot(index="cost_bps", columns="learner", values="sharpe")


def breakeven_cost(curve: pd.DataFrame) -> pd.Series:
    """Linear interpolation of the cost at which each learner's Sharpe reaches zero."""
    out = {}
    for col in curve.columns:
        s = curve[col].dropna()
        if s.empty or s.iloc[0] <= 0:
            out[col] = 0.0
            continue
        below = s[s <= 0]
        if below.empty:
            out[col] = float("inf")
            continue
        hi = below.index[0]
        lo = s.index[s.index.get_loc(hi) - 1]
        y_lo, y_hi = s.loc[lo], s.loc[hi]
        out[col] = float(lo + (hi - lo) * y_lo / (y_lo - y_hi))
    return pd.Series(out, name="breakeven_cost_bps")


__all__ = [
    "DEV_END",
    "DEV_START",
    "HOLDOUT_END",
    "HOLDOUT_START",
    "LearnerRun",
    "StudyConfig",
    "StudyData",
    "add_reference_books",
    "breakeven_cost",
    "build_learners",
    "cost_curve",
    "evaluate",
    "prepare",
    "regret_table",
    "run_all",
]
