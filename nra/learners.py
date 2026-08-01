"""Online learning algorithms for combining alpha signals.

The combination problem
-----------------------
At each rebalance round ``t`` the researcher must choose an allocation
``a_t`` over ``N`` signals before observing how those signals perform. After the
round the payoff vector ``g_t`` is revealed and the loss is ``l_t = -g_t``. The
allocation is a point in the probability simplex, so the combined book is a
convex mixture of the signal books.

The standard industry answer is to fit combination weights on a trailing window
and hold them. That answer assumes the joint distribution of signal returns is
stable, and it burns degrees of freedom on an estimate that is then applied out
of sample. Both assumptions are questionable when signals decay and rotate.

The online learning answer makes no distributional assumption at all. It targets
regret,

    R_T  =  sum_t <a_t, l_t>  -  min_{a in simplex} sum_t <a, l_t>,

the shortfall against the best single fixed allocation chosen with hindsight.
Algorithms with ``R_T = o(T)`` are called no-regret: their average performance
converges to that of the best fixed signal even if the loss sequence is chosen
adversarially. Hedge attains ``R_T <= sqrt(T ln N / 2)`` for losses in ``[0, 1]``
(Freund and Schapire, 1997; Cesa-Bianchi and Lugosi, 2006, Theorem 2.2).

Regret against the best FIXED signal is the wrong target when the best signal
changes. Fixed Share (Herbster and Warmuth, 1998) bounds tracking regret against
the best sequence of signals with at most ``k`` switches, which is the natural
formalisation of alpha decay and factor rotation.

Every learner here is strictly causal: :meth:`OnlineLearner.predict` is called
before the round's losses are revealed, and :meth:`OnlineLearner.update` is the
only place those losses enter.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

EPS = 1e-12


# --------------------------------------------------------------------------
# utilities
# --------------------------------------------------------------------------


def project_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection of ``v`` onto the probability simplex.

    Implements the sort-based algorithm of Duchi, Shalev-Shwartz, Singer and
    Chandra (2008), which runs in ``O(N log N)``.
    """
    n = v.shape[0]
    u = np.sort(v)[::-1]
    css = np.cumsum(u)
    rho_candidates = u * np.arange(1, n + 1) > (css - 1.0)
    if not rho_candidates.any():
        return np.full(n, 1.0 / n)
    rho = np.nonzero(rho_candidates)[0][-1]
    theta = (css[rho] - 1.0) / (rho + 1.0)
    return np.maximum(v - theta, 0.0)


def _softmax(neg_scaled: np.ndarray) -> np.ndarray:
    """Numerically stable softmax of ``neg_scaled``."""
    shifted = neg_scaled - neg_scaled.max()
    weights = np.exp(shifted)
    total = weights.sum()
    if not np.isfinite(total) or total <= 0:
        return np.full(neg_scaled.shape[0], 1.0 / neg_scaled.shape[0])
    return weights / total


# --------------------------------------------------------------------------
# base class
# --------------------------------------------------------------------------


class OnlineLearner(ABC):
    """Base class for a causal allocation rule over ``n_experts`` signals."""

    name: str = "learner"

    def __init__(self, n_experts: int) -> None:
        self.n = n_experts
        self.t = 0

    @abstractmethod
    def predict(self) -> np.ndarray:
        """Allocation for the current round, decided before losses are seen."""

    @abstractmethod
    def update(self, losses: np.ndarray) -> None:
        """Absorb the losses of the round just completed."""

    def run(self, losses: np.ndarray) -> np.ndarray:
        """Play the whole loss sequence and return the allocations used.

        ``losses`` has shape ``(T, N)``. Row ``t`` is revealed only after the
        allocation for round ``t`` has been recorded, which is what makes the
        output usable as a backtest.
        """
        allocations = np.empty_like(losses)
        for t in range(losses.shape[0]):
            allocations[t] = self.predict()
            self.update(losses[t])
        return allocations


# --------------------------------------------------------------------------
# learners
# --------------------------------------------------------------------------


class Uniform(OnlineLearner):
    """Equal weight on every signal. Learns nothing and is hard to beat."""

    name = "uniform"

    def predict(self) -> np.ndarray:
        return np.full(self.n, 1.0 / self.n)

    def update(self, losses: np.ndarray) -> None:
        self.t += 1


class FollowTheLeader(OnlineLearner):
    """Put everything on whichever signal has the lowest cumulative loss.

    Included as a cautionary baseline. Follow the leader has linear worst-case
    regret: an adversary can make it switch immediately before every reversal.
    It is also what a researcher does informally when picking last year's best
    signal, so its empirical behaviour is worth measuring.
    """

    name = "ftl"

    def __init__(self, n_experts: int) -> None:
        super().__init__(n_experts)
        self.cumulative = np.zeros(n_experts)

    def predict(self) -> np.ndarray:
        if self.t == 0:
            return np.full(self.n, 1.0 / self.n)
        allocation = np.zeros(self.n)
        allocation[int(np.argmin(self.cumulative))] = 1.0
        return allocation

    def update(self, losses: np.ndarray) -> None:
        self.cumulative += losses
        self.t += 1


class Hedge(OnlineLearner):
    """Exponentially weighted average forecaster with a fixed learning rate.

    With losses bounded in a range of width ``R`` and horizon ``T`` known in
    advance, the rate ``eta = sqrt(8 ln N / T) / R`` gives

        R_T <= R * sqrt(T ln N / 2).

    The dependence on ``R`` and ``T`` is the practical weakness of this
    algorithm and the reason :class:`AdaHedge` exists.
    """

    name = "hedge"

    def __init__(self, n_experts: int, eta: float) -> None:
        super().__init__(n_experts)
        self.eta = float(eta)
        self.cumulative = np.zeros(n_experts)

    @staticmethod
    def theoretical_eta(n_experts: int, horizon: int, loss_range: float) -> float:
        """The horizon-tuned rate that attains the standard bound."""
        return np.sqrt(8.0 * np.log(n_experts) / max(horizon, 1)) / max(loss_range, EPS)

    @staticmethod
    def regret_bound(n_experts: int, horizon: int, loss_range: float) -> float:
        """``R * sqrt(T ln N / 2)``, the bound attained by the tuned rate."""
        return loss_range * np.sqrt(horizon * np.log(n_experts) / 2.0)

    def predict(self) -> np.ndarray:
        return _softmax(-self.eta * self.cumulative)

    def update(self, losses: np.ndarray) -> None:
        self.cumulative += losses
        self.t += 1


class AdaHedge(OnlineLearner):
    """Parameter-free Hedge that tunes its own learning rate.

    Follows de Rooij, van Erven, Grunwald and Koolen (2014). The rate is set to
    ``eta_t = ln(N) / Delta_{t-1}`` where ``Delta`` accumulates the mixability
    gap, the difference between the realised mixture loss and the smoother
    "mix loss". The resulting regret bound is scale free and adapts to the
    difficulty of the sequence, so no loss range and no horizon need be known.

    This is the algorithm a practitioner would actually deploy, because the loss
    range of a portfolio return stream is not known in advance and changes with
    the volatility regime.
    """

    name = "adahedge"

    def __init__(self, n_experts: int) -> None:
        super().__init__(n_experts)
        self.cumulative = np.zeros(n_experts)
        self.delta = 0.0
        self.eta_history: list[float] = []

    def _eta(self) -> float:
        if self.delta <= EPS:
            return np.inf
        return np.log(self.n) / self.delta

    def predict(self) -> np.ndarray:
        eta = self._eta()
        self.eta_history.append(eta)
        if not np.isfinite(eta):
            # Infinite rate is follow the leader, split across ties.
            best = self.cumulative == self.cumulative.min()
            return best / best.sum()
        return _softmax(-eta * self.cumulative)

    def update(self, losses: np.ndarray) -> None:
        eta = self._eta()
        allocation = self.predict_no_record(eta)
        hedge_loss = float(allocation @ losses)
        if not np.isfinite(eta):
            mix_loss = float(losses.min())
        else:
            shifted = -eta * (losses - losses.min())
            mix_loss = float(losses.min() - np.log(allocation @ np.exp(shifted) + EPS) / eta)
        self.delta += max(hedge_loss - mix_loss, 0.0)
        self.cumulative += losses
        self.t += 1

    def predict_no_record(self, eta: float) -> np.ndarray:
        if not np.isfinite(eta):
            best = self.cumulative == self.cumulative.min()
            return best / best.sum()
        return _softmax(-eta * self.cumulative)


class FixedShare(OnlineLearner):
    """Hedge with a share of mass redistributed uniformly every round.

    Herbster and Warmuth (1998). After the multiplicative update, a fraction
    ``alpha`` of the total weight is shared out equally, which stops any signal's
    weight from collapsing to zero. That floor is what allows the algorithm to
    recover when a previously poor signal starts working again, and it converts
    the guarantee from regret against the best fixed signal into regret against
    the best sequence of signals with at most ``k`` switches:

        R_T^{k-shift} <= (k + 1) ln N + T * H(alpha) terms,

    minimised at ``alpha = k / (T - 1)``.

    This is the learner that takes alpha decay seriously: it assumes from the
    outset that the identity of the best signal is not constant.
    """

    name = "fixedshare"

    def __init__(self, n_experts: int, eta: float, alpha: float = 0.01) -> None:
        super().__init__(n_experts)
        self.eta = float(eta)
        self.alpha = float(alpha)
        self.weights = np.full(n_experts, 1.0 / n_experts)

    @staticmethod
    def optimal_alpha(horizon: int, switches: int) -> float:
        return min(max(switches / max(horizon - 1, 1), 1e-6), 0.5)

    def predict(self) -> np.ndarray:
        return self.weights.copy()

    def update(self, losses: np.ndarray) -> None:
        scaled = -self.eta * (losses - losses.min())
        updated = self.weights * np.exp(scaled)
        total = updated.sum()
        updated = updated / total if total > 0 else np.full(self.n, 1.0 / self.n)
        self.weights = (1.0 - self.alpha) * updated + self.alpha / self.n
        self.t += 1


class OnlineGradientDescent(OnlineLearner):
    """Projected online gradient descent on the simplex.

    Zinkevich (2003). With step size ``eta_t = D / (G sqrt(t))`` the regret is
    ``O(D G sqrt(T))`` for any convex loss, where ``D`` is the diameter of the
    decision set and ``G`` bounds the gradient norm. The loss here is linear in
    the allocation, so the gradient is the loss vector itself.

    Unlike Hedge, the regret has no ``ln N`` factor but a worse dependence on the
    geometry. Comparing the two on the same data shows which of those constants
    matters at realistic ``N``.
    """

    name = "ogd"

    def __init__(self, n_experts: int, grad_bound: float) -> None:
        super().__init__(n_experts)
        self.allocation = np.full(n_experts, 1.0 / n_experts)
        self.diameter = np.sqrt(2.0)
        self.grad_bound = max(float(grad_bound), EPS)

    def predict(self) -> np.ndarray:
        return self.allocation.copy()

    def update(self, losses: np.ndarray) -> None:
        self.t += 1
        step = self.diameter / (self.grad_bound * np.sqrt(self.t))
        self.allocation = project_simplex(self.allocation - step * losses)


# --------------------------------------------------------------------------
# hindsight comparators
# --------------------------------------------------------------------------


def best_fixed_expert(losses: np.ndarray) -> tuple[int, float]:
    """Index and cumulative loss of the best single signal chosen with hindsight."""
    totals = losses.sum(axis=0)
    idx = int(np.argmin(totals))
    return idx, float(totals[idx])


def best_fixed_mixture(losses: np.ndarray) -> tuple[np.ndarray, float]:
    """Best fixed point of the simplex with hindsight.

    The cumulative loss is linear in the allocation, so the minimiser over the
    simplex is always a vertex. The best fixed mixture therefore coincides with
    the best fixed signal, which is worth stating rather than proving numerically
    every time.
    """
    idx, total = best_fixed_expert(losses)
    allocation = np.zeros(losses.shape[1])
    allocation[idx] = 1.0
    return allocation, total


def best_k_shift_sequence(losses: np.ndarray, k: int) -> tuple[np.ndarray, float]:
    """Best sequence of signals using at most ``k`` switches, by dynamic programming.

    State is ``(round, current signal, switches used)`` and the recursion is a
    shortest-path problem on a trellis, solved in ``O(T N k)``. This is the
    comparator that :class:`FixedShare` is designed to track, so computing it
    turns the tracking regret bound into a number that can be checked rather
    than quoted.

    Returns the chosen signal index for each round and the comparator's
    cumulative loss.
    """
    T, N = losses.shape
    if k < 0:
        raise ValueError("k must be non-negative")
    k = min(k, T - 1) if T > 1 else 0

    inf = np.inf
    cost = np.full((N, k + 1), inf)
    cost[:, 0] = losses[0]
    back = np.zeros((T, N, k + 1), dtype=np.int32)

    for t in range(1, T):
        new_cost = np.full((N, k + 1), inf)
        for s in range(k + 1):
            stay = cost[:, s]
            if s > 0:
                best_prev = float(np.min(cost[:, s - 1]))
                best_idx = int(np.argmin(cost[:, s - 1]))
                switch = np.full(N, best_prev)
                use_switch = switch < stay
                # Staying on the same signal is never worse when the previous
                # best was that signal itself, so exclude self-switches.
                use_switch &= np.arange(N) != best_idx
                new_cost[:, s] = np.where(use_switch, switch, stay) + losses[t]
                back[t, :, s] = np.where(use_switch, best_idx, np.arange(N))
            else:
                new_cost[:, s] = stay + losses[t]
                back[t, :, s] = np.arange(N)
        cost = new_cost

    final_idx = np.unravel_index(int(np.argmin(cost)), cost.shape)
    total = float(cost[final_idx])
    path = np.zeros(T, dtype=np.int32)
    node, switches = final_idx
    for t in range(T - 1, -1, -1):
        path[t] = node
        if t > 0:
            prev = int(back[t, node, switches])
            if prev != node:
                switches -= 1
            node = prev
    return path, total


# --------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------


def default_learners(n_experts: int, horizon: int, loss_range: float) -> dict[str, OnlineLearner]:
    """Instantiate the learner set used in the study.

    ``loss_range`` and ``horizon`` are needed only by the tuned variants. They
    are estimated on the development sample and then frozen, so the holdout
    never informs a learning rate.
    """
    eta = Hedge.theoretical_eta(n_experts, horizon, loss_range)
    return {
        "uniform": Uniform(n_experts),
        "ftl": FollowTheLeader(n_experts),
        "hedge": Hedge(n_experts, eta=eta),
        "adahedge": AdaHedge(n_experts),
        "fixedshare": FixedShare(n_experts, eta=eta, alpha=FixedShare.optimal_alpha(horizon, 20)),
        "ogd": OnlineGradientDescent(n_experts, grad_bound=loss_range),
    }


__all__ = [
    "AdaHedge",
    "FixedShare",
    "FollowTheLeader",
    "Hedge",
    "OnlineGradientDescent",
    "OnlineLearner",
    "Uniform",
    "best_fixed_expert",
    "best_fixed_mixture",
    "best_k_shift_sequence",
    "default_learners",
    "project_simplex",
]
