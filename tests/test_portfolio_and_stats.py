"""Tests for portfolio construction, cost accounting and the statistics module."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nra import portfolio, stats


@pytest.fixture()
def toy_panel() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2000-01-03", periods=1000)
    return pd.DataFrame(rng.normal(0.0, 0.01, size=(len(dates), 8)), index=dates,
                        columns=[f"A{i}" for i in range(8)])


# --------------------------------------------------------------------------
# portfolio construction
# --------------------------------------------------------------------------


def test_weights_are_dollar_neutral_and_unit_gross(toy_panel: pd.DataFrame) -> None:
    rng = np.random.default_rng(5)
    sig = pd.DataFrame(rng.normal(size=toy_panel.shape), index=toy_panel.index, columns=toy_panel.columns)
    rebal = toy_panel.index[::21]
    w = portfolio.signal_weights(sig, rebal, min_names=4)
    assert np.allclose(w.sum(axis=1), 0.0, atol=1e-12), "book is not dollar neutral"
    assert np.allclose(w.abs().sum(axis=1), 1.0, atol=1e-12), "gross exposure is not one"


def test_a_thin_cross_section_is_refused(toy_panel: pd.DataFrame) -> None:
    """Fewer names than ``min_names`` must produce a flat book, not a concentrated one."""
    rng = np.random.default_rng(5)
    sig = pd.DataFrame(rng.normal(size=toy_panel.shape), index=toy_panel.index, columns=toy_panel.columns)
    rebal = toy_panel.index[::21]
    w = portfolio.signal_weights(sig, rebal, min_names=toy_panel.shape[1] + 1)
    assert np.allclose(w.to_numpy(), 0.0), "a cross-section below the minimum was traded anyway"


def test_weights_are_invariant_to_a_monotone_transform_of_the_signal(toy_panel: pd.DataFrame) -> None:
    """Rank construction means only the ordering of the signal can matter."""
    rng = np.random.default_rng(6)
    sig = pd.DataFrame(rng.normal(size=toy_panel.shape), index=toy_panel.index, columns=toy_panel.columns)
    rebal = toy_panel.index[::21]
    a = portfolio.signal_weights(sig, rebal)
    b = portfolio.signal_weights(np.exp(3.0 * sig) + 7.0, rebal)
    pd.testing.assert_frame_equal(a, b, atol=1e-12)


def test_costs_are_zero_when_the_book_does_not_change(toy_panel: pd.DataFrame) -> None:
    rebal = toy_panel.index[::21]
    target = pd.DataFrame(0.0, index=rebal, columns=toy_panel.columns)
    target["A0"] = 0.5
    target["A1"] = -0.5
    result = portfolio.backtest_weights(target, toy_panel, cost_bps=25.0, drift=False)
    # The book is put on the day after the first rebalance date and never moves
    # again, so that single trade is the only cost the run may incur.
    entry = toy_panel.index[toy_panel.index.get_loc(rebal[0]) + 1]
    assert result.cost.loc[entry] > 0, "the opening trade was not charged for"
    assert result.cost.drop(index=entry).sum() < 1e-12, "an unchanged target incurred a further cost"


def test_costs_scale_linearly_with_the_assumed_rate(toy_panel: pd.DataFrame) -> None:
    rng = np.random.default_rng(8)
    rebal = toy_panel.index[::21]
    target = pd.DataFrame(rng.normal(size=(len(rebal), toy_panel.shape[1])), index=rebal,
                          columns=toy_panel.columns)
    target = target.div(target.abs().sum(axis=1), axis=0)
    a = portfolio.backtest_weights(target, toy_panel, cost_bps=10.0)
    b = portfolio.backtest_weights(target, toy_panel, cost_bps=20.0)
    assert np.allclose(2.0 * a.cost.to_numpy(), b.cost.to_numpy(), atol=1e-15)
    assert np.allclose(a.gross.to_numpy(), b.gross.to_numpy(), atol=1e-15), "cost changed the gross return"


def test_turnover_of_a_full_flip_is_one(toy_panel: pd.DataFrame) -> None:
    rebal = toy_panel.index[::21]
    target = pd.DataFrame(0.0, index=rebal, columns=toy_panel.columns)
    sign = np.where(np.arange(len(rebal)) % 2 == 0, 1.0, -1.0)
    target["A0"] = 0.5 * sign
    target["A1"] = -0.5 * sign
    result = portfolio.backtest_weights(target, toy_panel, cost_bps=0.0, drift=False)
    flips = result.turnover[result.turnover > 0]
    assert np.allclose(flips.iloc[1:].to_numpy(), 1.0, atol=1e-9)


def test_netting_reduces_traded_notional(toy_panel: pd.DataFrame) -> None:
    """Two opposing books traded together must cost less than the two traded apart."""
    rng = np.random.default_rng(9)
    rebal = toy_panel.index[::21]
    raw = pd.DataFrame(rng.normal(size=(len(rebal), toy_panel.shape[1])), index=rebal,
                       columns=toy_panel.columns)
    a = raw.sub(raw.mean(axis=1), axis=0)
    a = a.div(a.abs().sum(axis=1), axis=0)
    b = -a  # perfectly opposing book

    combined = portfolio.combine_weights({"a": a, "b": b},
                                         pd.DataFrame(0.5, index=rebal, columns=["a", "b"]),
                                         renormalise=False)
    assert combined.abs().sum(axis=1).max() < 1e-12, "opposing books did not net to flat"

    cost_apart = (portfolio.backtest_weights(a, toy_panel, cost_bps=10.0).cost.sum()
                  + portfolio.backtest_weights(b, toy_panel, cost_bps=10.0).cost.sum())
    cost_together = portfolio.backtest_weights(combined, toy_panel, cost_bps=10.0).cost.sum()
    assert cost_together < cost_apart


def test_combine_weights_reproduces_a_single_book(toy_panel: pd.DataFrame) -> None:
    rng = np.random.default_rng(10)
    rebal = toy_panel.index[::21]
    books = {}
    for name in ("x", "y"):
        raw = pd.DataFrame(rng.normal(size=(len(rebal), toy_panel.shape[1])), index=rebal,
                           columns=toy_panel.columns)
        centred = raw.sub(raw.mean(axis=1), axis=0)
        books[name] = centred.div(centred.abs().sum(axis=1), axis=0)
    alloc = pd.DataFrame({"x": 1.0, "y": 0.0}, index=rebal)
    combined = portfolio.combine_weights(books, alloc)
    pd.testing.assert_frame_equal(combined, books["x"], atol=1e-12)


# --------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------


def test_sharpe_matches_a_hand_computation() -> None:
    r = pd.Series([0.01, -0.005, 0.02, 0.0, 0.007])
    expected = r.mean() / r.std(ddof=1) * np.sqrt(252)
    assert abs(stats.sharpe(r) - expected) < 1e-12


def test_newey_west_coefficients_match_ols() -> None:
    """Any sandwich estimator shares OLS coefficients; only the errors differ."""
    rng = np.random.default_rng(12)
    n = 500
    X = pd.DataFrame({"f1": rng.normal(size=n), "f2": rng.normal(size=n)})
    y = pd.Series(0.3 + 1.5 * X["f1"] - 0.4 * X["f2"] + rng.normal(0.0, 0.5, size=n))
    result = stats.newey_west_ols(y, X, lags=0)
    Xv = np.column_stack([np.ones(n), X.to_numpy()])
    beta = np.linalg.lstsq(Xv, y.to_numpy(), rcond=None)[0]
    assert np.allclose(result.params.to_numpy(), beta, atol=1e-9)
    assert abs(result.params["alpha"] - 0.3) < 0.1
    assert abs(result.params["f1"] - 1.5) < 0.1


def test_zero_lag_standard_errors_are_white_not_ols() -> None:
    """At zero lags this is White's estimator, which differs from OLS under
    heteroskedasticity. The distinction is worth a test because it is easy to
    describe the estimator wrongly in a write-up."""
    rng = np.random.default_rng(21)
    n = 4000
    x = rng.normal(size=n)
    y = pd.Series(0.2 + 1.0 * x + rng.normal(0.0, 0.2 + 1.5 * np.abs(x)))
    X = pd.DataFrame({"f1": x})

    white = stats.newey_west_ols(y, X, lags=0)
    resid = y.to_numpy() - np.column_stack([np.ones(n), x]) @ white.params.to_numpy()
    xtx_inv = np.linalg.pinv(np.column_stack([np.ones(n), x]).T @ np.column_stack([np.ones(n), x]))
    ols_se = np.sqrt(np.diag(xtx_inv) * (resid @ resid) / (n - 2))
    white_se = abs(white.params["f1"] / white.tstats["f1"])
    assert white_se > 1.2 * ols_se[1], (
        f"White standard error {white_se:.4f} was not wider than the OLS one {ols_se[1]:.4f} "
        "under strong heteroskedasticity"
    )


def test_newey_west_widens_standard_errors_under_autocorrelation() -> None:
    """With positively autocorrelated residuals the corrected t must be smaller."""
    rng = np.random.default_rng(13)
    n = 2000
    e = np.zeros(n)
    for t in range(1, n):
        e[t] = 0.8 * e[t - 1] + rng.normal(0.0, 0.1)
    X = pd.DataFrame({"f1": rng.normal(size=n)})
    y = pd.Series(0.05 + e)
    naive = stats.newey_west_ols(y, X, lags=0)
    corrected = stats.newey_west_ols(y, X, lags=20)
    assert abs(corrected.tstats["alpha"]) < abs(naive.tstats["alpha"])


def test_deflated_sharpe_falls_as_the_number_of_trials_rises() -> None:
    rng = np.random.default_rng(14)
    r = pd.Series(rng.normal(0.0005, 0.01, size=3000))
    few = stats.deflated_sharpe_ratio(r, n_trials=2, variance_of_trial_sr=1.0 / 3000)
    many = stats.deflated_sharpe_ratio(r, n_trials=500, variance_of_trial_sr=1.0 / 3000)
    assert many["dsr"] < few["dsr"]
    assert many["expected_max_sr_annual"] > few["expected_max_sr_annual"]


def test_expected_max_sharpe_grows_like_sqrt_two_log_n() -> None:
    for n in (100, 1000, 10000):
        approx = np.sqrt(2.0 * np.log(n))
        value = stats.expected_max_sharpe(n, variance_of_sr=1.0)
        assert 0.6 * approx < value < 1.2 * approx


def test_pbo_is_near_one_half_for_pure_noise() -> None:
    """Selecting among identical noise strategies must carry no information."""
    rng = np.random.default_rng(15)
    trials = pd.DataFrame(rng.normal(0.0, 0.01, size=(2400, 12)))
    out = stats.probability_of_backtest_overfitting(trials, n_splits=8)
    assert 0.3 < out["pbo"] < 0.7


def test_pbo_is_low_when_one_strategy_is_genuinely_better() -> None:
    rng = np.random.default_rng(16)
    trials = pd.DataFrame(rng.normal(0.0, 0.01, size=(2400, 12)))
    trials[0] = trials[0] + 0.004  # a persistent, real edge
    out = stats.probability_of_backtest_overfitting(trials, n_splits=8)
    assert out["pbo"] < 0.2
