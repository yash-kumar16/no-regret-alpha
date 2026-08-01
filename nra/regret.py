"""Regret diagnostics.

Regret is the quantity the online learning literature bounds, and it is the
quantity a practitioner rarely measures. Reporting it alongside the Sharpe ratio
answers a question a backtest cannot: how much was lost by not knowing in
advance which signal would work.

Three comparators are used.

``best_fixed``
    The single signal with the lowest cumulative loss over the whole sample.
    This is the classical Hedge comparator. Beating it is not required; matching
    it without hindsight is the guarantee.

``k_shift``
    The best sequence of signals allowed at most ``k`` changes, computed by
    dynamic programming. This is the comparator Fixed Share is built for, and
    the gap between it and ``best_fixed`` measures how much of the opportunity in
    the data comes from rotation rather than from one persistent winner.

``uniform``
    Equal weight throughout. Practically the most informative comparator,
    because a learner that cannot beat equal weight has not earned its
    complexity.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from nra.learners import best_fixed_expert, best_k_shift_sequence


@dataclass
class RegretDiagnostics:
    """Per-round regret paths for one learner."""

    learner: str
    cumulative_loss: pd.Series
    regret_vs_best_fixed: pd.Series
    regret_vs_running_best: pd.Series
    regret_vs_uniform: pd.Series
    regret_vs_k_shift: pd.Series
    allocation_entropy: pd.Series
    effective_experts: pd.Series
    theoretical_bound: pd.Series

    def final(self) -> dict[str, float]:
        return {
            "learner": self.learner,
            "final_regret_vs_best_fixed": float(self.regret_vs_best_fixed.iloc[-1]),
            "final_regret_vs_running_best": float(self.regret_vs_running_best.iloc[-1]),
            "rounds_beating_every_fixed_signal": int((self.regret_vs_running_best < 0).sum()),
            "final_regret_vs_uniform": float(self.regret_vs_uniform.iloc[-1]),
            "final_regret_vs_k_shift": float(self.regret_vs_k_shift.iloc[-1]),
            "final_bound": float(self.theoretical_bound.iloc[-1]),
            "bound_is_slack": bool(
                self.regret_vs_best_fixed.iloc[-1] <= self.theoretical_bound.iloc[-1]
            ),
            "mean_effective_experts": float(self.effective_experts.mean()),
        }


def loss_matrix(period_returns: pd.DataFrame) -> tuple[np.ndarray, pd.DatetimeIndex, list[str]]:
    """Convert signal period returns to a loss matrix, dropping incomplete rounds."""
    frame = period_returns.dropna(how="any")
    return -frame.to_numpy(), frame.index, list(frame.columns)


def hedge_bound_path(n_experts: int, loss_range: float, n_rounds: int) -> np.ndarray:
    """The ``R sqrt(t ln N / 2)`` bound evaluated at every round."""
    t = np.arange(1, n_rounds + 1)
    return loss_range * np.sqrt(t * np.log(n_experts) / 2.0)


def diagnose(
    name: str,
    allocations: np.ndarray,
    losses: np.ndarray,
    index: pd.DatetimeIndex,
    k_shift: int = 20,
    loss_range: float | None = None,
    k_shift_path: np.ndarray | None = None,
) -> RegretDiagnostics:
    """Compute the regret paths for one learner's allocation sequence."""
    realised = np.einsum("tj,tj->t", allocations, losses)
    cumulative = np.cumsum(realised)

    n_rounds, n_experts = losses.shape
    cum_expert = np.cumsum(losses, axis=0)
    idx_best, _ = best_fixed_expert(losses)
    # Regret is defined against the signal that is best over the whole sample,
    # which is the comparator the Hedge bound is stated for. The running minimum
    # over signals is a strictly harder comparator and is tracked separately, so
    # that a claim of the form "beat every fixed signal at that point" can be
    # checked rather than inferred from the wrong series.
    fixed_path = cum_expert[:, idx_best]
    running_best_path = cum_expert.min(axis=1)

    uniform_path = np.cumsum(losses.mean(axis=1))

    if k_shift_path is None:
        k_shift_path, _ = best_k_shift_sequence(losses, k_shift)
    shift_losses = losses[np.arange(n_rounds), k_shift_path]
    shift_cum = np.cumsum(shift_losses)

    with np.errstate(divide="ignore", invalid="ignore"):
        safe = np.clip(allocations, 1e-15, 1.0)
        entropy = -(safe * np.log(safe)).sum(axis=1)
    effective = np.exp(entropy)

    if loss_range is None:
        loss_range = float(losses.max() - losses.min())
    bound = hedge_bound_path(n_experts, loss_range, n_rounds)

    def make(arr: np.ndarray) -> pd.Series:
        return pd.Series(arr, index=index)

    return RegretDiagnostics(
        learner=name,
        cumulative_loss=make(cumulative),
        regret_vs_best_fixed=make(cumulative - fixed_path),
        regret_vs_running_best=make(cumulative - running_best_path),
        regret_vs_uniform=make(cumulative - uniform_path),
        regret_vs_k_shift=make(cumulative - shift_cum),
        allocation_entropy=make(entropy),
        effective_experts=make(effective),
        theoretical_bound=make(bound),
    )


def rotation_summary(losses: np.ndarray, index: pd.DatetimeIndex, max_k: int = 40) -> pd.DataFrame:
    """How much of the achievable loss reduction comes from switching signals.

    Reports the hindsight-optimal cumulative loss as a function of the number of
    switches allowed. A curve that keeps falling well past ``k = 0`` is direct
    evidence that no fixed combination is adequate, which is the empirical case
    for preferring a tracking algorithm over a fitted one.
    """
    rows = []
    for k in range(0, max_k + 1, max(max_k // 10, 1)):
        path, total = best_k_shift_sequence(losses, k)
        switches = int((np.diff(path) != 0).sum())
        rows.append({"k_allowed": k, "switches_used": switches, "cumulative_loss": total})
    frame = pd.DataFrame(rows).set_index("k_allowed")
    base = frame["cumulative_loss"].iloc[0]
    frame["improvement_vs_fixed"] = base - frame["cumulative_loss"]
    return frame


def rotation_placebo(
    losses: np.ndarray, max_k: int = 40, n_draws: int = 50, seed: int = 0
) -> pd.DataFrame:
    """Compare the hindsight rotation gain on real data against shuffled data.

    The best ``k``-switch sequence is chosen with full hindsight, so part of the
    improvement it shows over the best fixed signal is the hindsight itself
    rather than any real rotation. Shuffling the rounds destroys every temporal
    structure while leaving the cross-sectional distribution of returns intact,
    so the improvement curve on shuffled data measures the hindsight component
    alone.

    If the real curve does not clear the shuffled band, the rotation story is not
    supported by the data, and the ``oracle_shift`` comparator should be read as
    an upper bound on wishful thinking rather than as an attainable target.
    """
    rng = np.random.default_rng(seed)
    ks = list(range(0, max_k + 1, max(max_k // 8, 1)))

    real = {}
    base_real = best_k_shift_sequence(losses, 0)[1]
    for k in ks:
        real[k] = base_real - best_k_shift_sequence(losses, k)[1]

    draws = np.zeros((n_draws, len(ks)))
    for d in range(n_draws):
        shuffled = losses[rng.permutation(losses.shape[0])]
        base = best_k_shift_sequence(shuffled, 0)[1]
        for j, k in enumerate(ks):
            draws[d, j] = base - best_k_shift_sequence(shuffled, k)[1]

    return pd.DataFrame(
        {
            "real_improvement": [real[k] for k in ks],
            "placebo_mean": draws.mean(axis=0),
            "placebo_p95": np.percentile(draws, 95, axis=0),
            "placebo_p05": np.percentile(draws, 5, axis=0),
        },
        index=pd.Index(ks, name="k_allowed"),
    )


__all__ = [
    "RegretDiagnostics",
    "diagnose",
    "hedge_bound_path",
    "loss_matrix",
    "rotation_placebo",
    "rotation_summary",
]
