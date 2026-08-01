"""Fit-and-hold combination rules, expressed as causal learners.

These are the rules a systematic manager would actually reach for first, and the
ones an online learner has to beat to be worth anything. Each estimates a
combination from a trailing window of signal returns and applies it to the next
round only. They share the :class:`~nra.learners.OnlineLearner` interface, so
the same harness runs them, the same regret is measured against them, and no
rule gets to see data the others cannot.

The point of comparison is not that estimation is wrong. It is that estimation
carries a stationarity assumption and a variance cost that the regret framework
makes explicit: a no-regret learner pays ``O(sqrt(T ln N))`` in total for not
knowing the future, whatever the future is, while a fitted rule pays an
estimation error that is only bounded if the data-generating process holds still.
"""

from __future__ import annotations

import logging

import numpy as np

from nra.learners import OnlineLearner, project_simplex

EPS = 1e-12
logger = logging.getLogger(__name__)


class _Windowed(OnlineLearner):
    """Keeps a trailing window of loss vectors and refuses to act before it fills."""

    def __init__(self, n_experts: int, window: int, min_window: int | None = None) -> None:
        super().__init__(n_experts)
        self.window = int(window)
        self.min_window = int(min_window if min_window is not None else max(window // 2, 10))
        self._history: list[np.ndarray] = []

    def _returns(self) -> np.ndarray | None:
        if len(self._history) < self.min_window:
            return None
        block = np.array(self._history[-self.window :])
        return -block  # losses back to returns

    def update(self, losses: np.ndarray) -> None:
        self._history.append(np.asarray(losses, dtype=float))
        self.t += 1


class RollingMean(_Windowed):
    """Allocate in proportion to positive trailing mean return.

    The simplest possible fitted rule and a surprisingly strong one, because it
    estimates ``N`` numbers rather than the ``N(N+1)/2`` of a covariance matrix.
    """

    name = "roll_mean"

    def predict(self) -> np.ndarray:
        rets = self._returns()
        if rets is None:
            return np.full(self.n, 1.0 / self.n)
        mean = rets.mean(axis=0)
        positive = np.clip(mean, 0.0, None)
        total = positive.sum()
        return positive / total if total > EPS else np.full(self.n, 1.0 / self.n)


class RollingSharpe(_Windowed):
    """Allocate in proportion to positive trailing Sharpe ratio."""

    name = "roll_sharpe"

    def predict(self) -> np.ndarray:
        rets = self._returns()
        if rets is None:
            return np.full(self.n, 1.0 / self.n)
        sd = rets.std(axis=0, ddof=1)
        sr = np.divide(rets.mean(axis=0), sd, out=np.zeros(self.n), where=sd > EPS)
        positive = np.clip(sr, 0.0, None)
        total = positive.sum()
        return positive / total if total > EPS else np.full(self.n, 1.0 / self.n)


class RollingTopK(_Windowed):
    """Equal weight on the ``k`` signals with the best trailing Sharpe.

    This is the informal rule researchers apply when they retire a signal that
    stopped working. Measuring it explicitly gives the discretionary process a
    number.
    """

    name = "roll_topk"

    def __init__(self, n_experts: int, window: int, k: int = 5, min_window: int | None = None) -> None:
        super().__init__(n_experts, window, min_window)
        self.k = int(k)

    def predict(self) -> np.ndarray:
        rets = self._returns()
        if rets is None:
            return np.full(self.n, 1.0 / self.n)
        sd = rets.std(axis=0, ddof=1)
        sr = np.divide(rets.mean(axis=0), sd, out=np.zeros(self.n), where=sd > EPS)
        chosen = np.argsort(sr)[::-1][: self.k]
        allocation = np.zeros(self.n)
        allocation[chosen] = 1.0 / len(chosen)
        return allocation


class RollingMeanVariance(_Windowed):
    """Long-only mean-variance allocation with a shrunk covariance matrix.

    The covariance estimate is shrunk toward its diagonal by ``shrinkage``, in
    the spirit of Ledoit and Wolf (2004). Without shrinkage the estimate is
    close to singular for realistic window lengths and the allocation degenerates
    into a bet on estimation noise, which is itself a result worth showing.
    """

    name = "roll_mv"

    def __init__(
        self,
        n_experts: int,
        window: int,
        shrinkage: float = 0.5,
        risk_aversion: float = 1.0,
        min_window: int | None = None,
    ) -> None:
        super().__init__(n_experts, window, min_window)
        self.shrinkage = float(shrinkage)
        self.risk_aversion = float(risk_aversion)
        self.degenerate_rounds = 0
        if window <= n_experts:
            logger.warning(
                "roll_mv window of %d is not longer than the %d signals, so the covariance "
                "estimate is singular at every round and the rule reduces to equal weight",
                window, n_experts,
            )

    def predict(self) -> np.ndarray:
        rets = self._returns()
        if rets is None or rets.shape[0] <= self.n:
            # A covariance matrix cannot be estimated from fewer observations
            # than assets. Falling back to equal weight is the only safe answer,
            # but it makes the rule identical to the uniform benchmark, so the
            # degeneracy is recorded rather than hidden.
            self.degenerate_rounds += 1
            return np.full(self.n, 1.0 / self.n)
        mu = rets.mean(axis=0)
        cov = np.cov(rets, rowvar=False)
        target = np.diag(np.diag(cov))
        cov = (1.0 - self.shrinkage) * cov + self.shrinkage * target
        cov += np.eye(self.n) * 1e-10
        try:
            raw = np.linalg.solve(self.risk_aversion * cov, mu)
        except np.linalg.LinAlgError:
            return np.full(self.n, 1.0 / self.n)
        if not np.all(np.isfinite(raw)):
            return np.full(self.n, 1.0 / self.n)
        return project_simplex(raw / max(np.abs(raw).sum(), EPS))


def default_baselines(n_experts: int, window: int) -> dict[str, OnlineLearner]:
    return {
        "roll_mean": RollingMean(n_experts, window),
        "roll_sharpe": RollingSharpe(n_experts, window),
        "roll_topk": RollingTopK(n_experts, window, k=max(n_experts // 3, 1)),
        "roll_mv": RollingMeanVariance(n_experts, window),
    }


__all__ = [
    "RollingMean",
    "RollingMeanVariance",
    "RollingSharpe",
    "RollingTopK",
    "default_baselines",
]
