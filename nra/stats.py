"""Performance statistics and the multiple-testing corrections that go with them.

A Sharpe ratio quoted without reference to how many strategies were tried is not
evidence. This module implements the standard corrections:

* Probabilistic Sharpe Ratio and Deflated Sharpe Ratio, Bailey and Lopez de
  Prado (2014), which adjust for non-normal returns, sample length, and the
  number of independent trials.
* Probability of Backtest Overfitting via Combinatorially Symmetric Cross
  Validation, Bailey, Borwein, Lopez de Prado and Zhu (2017).
* Newey and West (1987) heteroskedasticity and autocorrelation consistent
  standard errors for factor regressions.

The Harvey, Liu and Zhu (2016) argument that a multiple-testing adjusted t
statistic should clear 3.0 rather than 2.0 is applied when reporting alphas.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats as sps

# --------------------------------------------------------------------------
# basic performance
# --------------------------------------------------------------------------


def annualised_return(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Annualised ARITHMETIC mean (mean per-period return x periods_per_year) -- an
    expected-return figure, NOT compounded growth. Use cagr() for compounded growth."""
    return float(returns.mean() * periods_per_year)


def cagr(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Compound annual growth rate from the realised return path (terminal wealth)."""
    r = returns.dropna()
    if len(r) == 0:
        return float("nan")
    total = float((1.0 + r).prod())
    return float(total ** (periods_per_year / len(r)) - 1.0) if total > 0 else -1.0


def annualised_vol(returns: pd.Series, periods_per_year: int = 252) -> float:
    return float(returns.std(ddof=1) * np.sqrt(periods_per_year))


def sharpe(returns: pd.Series, periods_per_year: int = 252) -> float:
    sd = returns.std(ddof=1)
    if sd == 0 or np.isnan(sd):
        return float("nan")
    return float(returns.mean() / sd * np.sqrt(periods_per_year))


def max_drawdown(returns: pd.Series) -> float:
    # Prepend initial wealth 1.0 so a first-period loss is measured from the true
    # starting peak (without this, an opening loss is treated as the peak -> MDD understated).
    wealth = np.concatenate([[1.0], (1.0 + returns.to_numpy()).cumprod()])
    return float((wealth / np.maximum.accumulate(wealth) - 1.0).min())


def performance_summary(returns: pd.Series, periods_per_year: int = 252) -> dict[str, float]:
    clean = returns.dropna()
    return {
        "n_periods": int(clean.shape[0]),
        "ann_return": annualised_return(clean, periods_per_year),
        "cagr": cagr(clean, periods_per_year),
        "ann_vol": annualised_vol(clean, periods_per_year),
        "sharpe": sharpe(clean, periods_per_year),
        "skew": float(sps.skew(clean)) if len(clean) > 2 else float("nan"),
        "kurtosis": float(sps.kurtosis(clean, fisher=False)) if len(clean) > 3 else float("nan"),
        "max_drawdown": max_drawdown(clean),
        "hit_rate": float((clean > 0).mean()),
    }


# --------------------------------------------------------------------------
# Sharpe ratio inference
# --------------------------------------------------------------------------


def sharpe_standard_error(sr: float, n: int, skew_: float, kurt: float) -> float:
    """Standard error of a Sharpe estimate under non-normal returns.

    Lo (2002) extended by Bailey and Lopez de Prado (2014). ``sr`` is per period,
    ``kurt`` is the non-excess kurtosis.
    """
    if n < 4:
        return float("nan")
    variance = (1.0 - skew_ * sr + (kurt - 1.0) / 4.0 * sr**2) / (n - 1.0)
    return float(np.sqrt(max(variance, 0.0)))


def probabilistic_sharpe_ratio(
    returns: pd.Series, benchmark_sr: float = 0.0, periods_per_year: int = 252
) -> float:
    """Probability that the true Sharpe exceeds ``benchmark_sr`` (annualised)."""
    clean = returns.dropna()
    n = len(clean)
    if n < 4:
        return float("nan")
    sr_period = float(clean.mean() / clean.std(ddof=1))
    bench_period = benchmark_sr / np.sqrt(periods_per_year)
    se = sharpe_standard_error(
        sr_period, n, float(sps.skew(clean)), float(sps.kurtosis(clean, fisher=False))
    )
    if not np.isfinite(se) or se == 0:
        return float("nan")
    return float(sps.norm.cdf((sr_period - bench_period) / se))


def expected_max_sharpe(n_trials: int, variance_of_sr: float = 1.0) -> float:
    """Expected maximum Sharpe across ``n_trials`` independent strategies with zero true Sharpe.

    Uses the standard extreme-value approximation

        E[max] ~ sqrt(V) * ((1 - g) Phi^{-1}(1 - 1/N) + g Phi^{-1}(1 - 1/(N e)))

    with ``g`` the Euler-Mascheroni constant, as given in Bailey and Lopez de
    Prado (2014). For large ``N`` this behaves like ``sqrt(2 ln N)``.
    """
    if n_trials < 2:
        return 0.0
    gamma = 0.5772156649015329
    a = sps.norm.ppf(1.0 - 1.0 / n_trials)
    b = sps.norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    return float(np.sqrt(variance_of_sr) * ((1.0 - gamma) * a + gamma * b))


def deflated_sharpe_ratio(
    returns: pd.Series,
    n_trials: int,
    variance_of_trial_sr: float | None = None,
    periods_per_year: int = 252,
) -> dict[str, float]:
    """Deflated Sharpe Ratio: the PSR against a benchmark set by the search effort.

    ``variance_of_trial_sr`` is the cross-sectional variance of the per-period
    Sharpe ratios of all trials attempted. Supplying it is what distinguishes a
    real deflation from a decorative one. When it is omitted the routine falls
    back to ``1 / n``, the variance of a Sharpe estimate under the null, which
    is the right default but is a much smaller number than a real trial set
    usually produces.
    """
    clean = returns.dropna()
    n = len(clean)
    if n < 4:
        return {"dsr": float("nan"), "sr_annual": float("nan"), "expected_max_sr_annual": float("nan")}
    sr_period = float(clean.mean() / clean.std(ddof=1))
    var_sr = 1.0 / n if variance_of_trial_sr is None else float(variance_of_trial_sr)
    e_max = expected_max_sharpe(n_trials, var_sr)
    se = sharpe_standard_error(
        sr_period, n, float(sps.skew(clean)), float(sps.kurtosis(clean, fisher=False))
    )
    dsr = float(sps.norm.cdf((sr_period - e_max) / se)) if se > 0 else float("nan")
    return {
        "dsr": dsr,
        "sr_annual": sr_period * np.sqrt(periods_per_year),
        "expected_max_sr_annual": e_max * np.sqrt(periods_per_year),
        "n_trials": int(n_trials),
    }


# --------------------------------------------------------------------------
# probability of backtest overfitting
# --------------------------------------------------------------------------


def probability_of_backtest_overfitting(
    trial_returns: pd.DataFrame, n_splits: int = 12, metric: str = "sharpe"
) -> dict[str, float]:
    """Combinatorially Symmetric Cross Validation.

    ``trial_returns`` holds one column per strategy variant tried. The sample is
    cut into ``n_splits`` contiguous blocks; every balanced split of those blocks
    into a training half and a testing half is enumerated; the variant that wins
    in training is located in the test-set ranking; and the probability that the
    in-sample winner lands in the bottom half out of sample is reported.

    A value near 0.5 means the selection procedure carries no information, which
    is the honest verdict on most backtest-driven research.
    """
    frame = trial_returns.dropna(how="any")
    n_obs, n_trials = frame.shape
    if n_trials < 2:
        raise ValueError("PBO requires at least two trials")
    if n_splits % 2 != 0:
        raise ValueError("n_splits must be even")

    block_size = n_obs // n_splits
    if block_size < 2:
        raise ValueError("sample too short for the requested number of splits")
    blocks = [frame.iloc[i * block_size : (i + 1) * block_size] for i in range(n_splits)]

    def score(sample: pd.DataFrame) -> np.ndarray:
        if metric == "sharpe":
            sd = sample.std(ddof=1).replace(0.0, np.nan)
            return (sample.mean() / sd).to_numpy()
        return sample.mean().to_numpy()

    half = n_splits // 2
    logits: list[float] = []
    for train_idx in combinations(range(n_splits), half):
        test_idx = tuple(i for i in range(n_splits) if i not in train_idx)
        train = pd.concat([blocks[i] for i in train_idx])
        test = pd.concat([blocks[i] for i in test_idx])
        train_score = score(train)
        test_score = score(test)
        if np.all(np.isnan(train_score)) or np.all(np.isnan(test_score)):
            continue
        best = int(np.nanargmax(train_score))
        order = sps.rankdata(np.nan_to_num(test_score, nan=-np.inf))
        relative_rank = order[best] / (n_trials + 1.0)
        relative_rank = min(max(relative_rank, 1e-6), 1 - 1e-6)
        logits.append(float(np.log(relative_rank / (1.0 - relative_rank))))

    arr = np.array(logits)
    return {
        "pbo": float((arr < 0).mean()),
        "n_combinations": int(arr.size),
        "median_logit": float(np.median(arr)) if arr.size else float("nan"),
    }


# --------------------------------------------------------------------------
# factor regressions
# --------------------------------------------------------------------------


@dataclass
class RegressionResult:
    params: pd.Series
    tstats: pd.Series
    r2: float
    n: int
    lags: int

    def to_row(self) -> dict[str, float]:
        row: dict[str, float] = {"n": self.n, "r2": self.r2, "nw_lags": self.lags}
        for k in self.params.index:
            row[f"beta_{k}"] = float(self.params[k])
            row[f"t_{k}"] = float(self.tstats[k])
        return row


def newey_west_ols(y: pd.Series, X: pd.DataFrame, lags: int | None = None) -> RegressionResult:
    """OLS with Newey-West standard errors and a fitted intercept.

    The default lag length follows the common rule ``floor(4 (n/100)^{2/9})``
    with a Bartlett kernel. Autocorrelation in a daily strategy return series is
    the norm, and ignoring it inflates t statistics on the intercept.

    Note that at ``lags = 0`` this is White's heteroskedasticity-consistent
    estimator, not textbook OLS. The coefficients coincide with OLS for any
    sandwich estimator; the standard errors do not.
    """
    frame = pd.concat([y.rename("y"), X], axis=1).dropna()
    yv = frame["y"].to_numpy()
    Xv = np.column_stack([np.ones(len(frame)), frame[X.columns].to_numpy()])
    names = ["alpha", *list(X.columns)]
    n, k = Xv.shape
    if n <= k:
        raise ValueError("not enough observations for the regression")

    xtx_inv = np.linalg.pinv(Xv.T @ Xv)
    beta = xtx_inv @ Xv.T @ yv
    resid = yv - Xv @ beta

    if lags is None:
        lags = int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
    lags = max(int(lags), 0)

    S = (Xv * resid[:, None]).T @ (Xv * resid[:, None])
    for l in range(1, lags + 1):
        w = 1.0 - l / (lags + 1.0)
        u = Xv[l:] * resid[l:, None]
        v = Xv[:-l] * resid[:-l, None]
        gamma = u.T @ v
        S += w * (gamma + gamma.T)

    # Small-sample degrees-of-freedom correction. Without it the sandwich
    # estimator is mildly liberal and the intercept t statistic, which is the
    # coefficient this whole exercise turns on, is overstated.
    cov = (n / (n - k)) * (xtx_inv @ S @ xtx_inv)
    se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    tss = float(((yv - yv.mean()) ** 2).sum())
    r2 = 1.0 - float((resid**2).sum()) / tss if tss > 0 else float("nan")

    return RegressionResult(
        params=pd.Series(beta, index=names),
        tstats=pd.Series(np.divide(beta, se, out=np.full_like(beta, np.nan), where=se > 0), index=names),
        r2=r2,
        n=n,
        lags=lags,
    )


def factor_alpha(
    returns: pd.Series, factors: pd.DataFrame, periods_per_year: int = 252
) -> dict[str, float]:
    """Annualised alpha of ``returns`` against ``factors``, with Newey-West t.

    A ``passes_hlz`` flag records whether the alpha t statistic clears the 3.0
    hurdle that Harvey, Liu and Zhu (2016) argue is the appropriate threshold
    once the number of factors already published is taken into account.
    """
    result = newey_west_ols(returns, factors)
    t_alpha = float(result.tstats["alpha"])
    return {
        "alpha_annual": float(result.params["alpha"]) * periods_per_year,
        "t_alpha_nw": t_alpha,
        "passes_t2": abs(t_alpha) > 2.0,
        "passes_hlz_t3": abs(t_alpha) > 3.0,
        "r2": result.r2,
        "n": result.n,
        "nw_lags": result.lags,
        **{f"beta_{k}": float(v) for k, v in result.params.items() if k != "alpha"},
    }


# --------------------------------------------------------------------------
# inference on differences between strategies
# --------------------------------------------------------------------------


def stationary_block_bootstrap(
    frame: pd.DataFrame, statistic, n_draws: int = 2000, block: int = 21, seed: int = 0
) -> np.ndarray:
    """Resample a return panel in blocks and recompute ``statistic`` on each draw.

    Blocks of consecutive observations are drawn with replacement, following
    Politis and Romano (1994), so that the autocorrelation and the
    cross-sectional dependence within a block survive the resampling. Both matter
    here: strategy returns are serially correlated, and two combination rules
    built from the same fifteen signals are heavily correlated with each other,
    which is the whole reason a naive standard error on the difference between
    them would be far too wide.

    ``statistic`` receives a DataFrame with the same columns and returns a scalar
    or a 1-d array.
    """
    rng = np.random.default_rng(seed)
    clean = frame.dropna(how="any")
    n = len(clean)
    if n < 2 * block:
        raise ValueError("sample too short for the requested block length")
    values = clean.to_numpy()
    p = 1.0 / block  # geometric restart probability -> expected block length = `block`

    draws = []
    for _ in range(n_draws):
        # true Politis-Romano stationary bootstrap: geometric (random) block lengths,
        # random block starts, and wrap-around, so block boundaries are not fixed.
        restart = rng.random(n) < p
        restart[0] = True
        heads = np.flatnonzero(restart)                 # block-start positions in the output
        seglen = np.diff(np.append(heads, n))
        block_start = np.repeat(rng.integers(0, n, size=heads.size), seglen)
        offset = np.arange(n) - np.repeat(heads, seglen)
        idx = (block_start + offset) % n                # wrap-around
        draws.append(statistic(pd.DataFrame(values[idx], columns=clean.columns)))
    return np.asarray(draws)


def sharpe_difference_test(
    a: pd.Series, b: pd.Series, n_draws: int = 2000, block: int = 21, seed: int = 0
) -> dict[str, float]:
    """Bootstrap the difference in Sharpe ratio between two return series.

    Both series are resampled with the SAME block indices, which preserves their
    contemporaneous correlation. Two rules built from the same signal library
    move together, so a test that ignored that correlation would be far too
    conservative and would fail to detect a difference that is real.
    """
    frame = pd.concat([a.rename("a"), b.rename("b")], axis=1)
    clean = frame.dropna(how="any")  # observed must use the SAME joint sample as the bootstrap
    observed = sharpe(clean["a"]) - sharpe(clean["b"])
    draws = stationary_block_bootstrap(
        frame, lambda f: sharpe(f["a"]) - sharpe(f["b"]), n_draws, block, seed
    )
    se = float(np.std(draws, ddof=1))
    return {
        "difference": float(observed),
        "bootstrap_se": se,
        "t": float(observed / se) if se > 0 else float("nan"),
        "p_two_sided": float(2.0 * min((draws > 0).mean(), (draws < 0).mean())),
    }


__all__ = [
    "RegressionResult",
    "sharpe_difference_test",
    "stationary_block_bootstrap",
    "annualised_return",
    "annualised_vol",
    "deflated_sharpe_ratio",
    "expected_max_sharpe",
    "factor_alpha",
    "max_drawdown",
    "newey_west_ols",
    "performance_summary",
    "probabilistic_sharpe_ratio",
    "probability_of_backtest_overfitting",
    "sharpe",
    "sharpe_standard_error",
]
