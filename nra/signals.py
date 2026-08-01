"""Cross-sectional signal library.

Every signal in this module is a function of the return panel alone. No
fundamental, accounting or index-membership data is used. That restriction is
deliberate: point-in-time alignment of fundamentals is the single largest source
of look-ahead bias in student-built factor research, and avoiding the data class
entirely is more honest than claiming an alignment that cannot be verified from
public files.

Conventions
-----------
* A signal is a DataFrame with the same index and columns as the return panel.
* Higher signal value means higher expected return. Anomalies whose published
  direction is negative (low volatility, short-term reversal) are sign-flipped
  here so that every signal points the same way.
* A signal value at date ``t`` uses returns up to and including ``t``. The
  one-period execution lag is applied later, in :mod:`nra.portfolio`, so that
  the lag is visible in one place and can be tested.
* All windows are expressed in trading days: 21 to a month, 252 to a year.

Each entry in :data:`SIGNAL_SPECS` records the published reference for the
anomaly so that the signal set can be audited against the literature rather than
treated as a set of free parameters.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MONTH = 21
YEAR = 252


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _log1p(panel: pd.DataFrame) -> pd.DataFrame:
    """Log returns, used so that cumulative returns over a window are a sum."""
    return np.log1p(panel.clip(lower=-0.99))


def _cum_return(panel: pd.DataFrame, start_lag: int, end_lag: int) -> pd.DataFrame:
    """Cumulative return over the window ``[t - start_lag, t - end_lag]`` inclusive.

    ``start_lag > end_lag >= 0``. With ``end_lag = 21`` the most recent month is
    skipped, which is the standard construction for medium-term momentum and
    removes the contaminating short-term reversal effect.
    """
    if start_lag <= end_lag:
        raise ValueError("start_lag must exceed end_lag")
    window = start_lag - end_lag + 1
    cum = _log1p(panel).rolling(window, min_periods=window).sum()
    return cum.shift(end_lag)


def _market(panel: pd.DataFrame) -> pd.Series:
    """Equal-weighted return on the assets in the panel, used as the market proxy.

    The French factor files are used for evaluation, not for signal construction,
    so that a signal never depends on a series that is unavailable over part of
    the sample.
    """
    return panel.mean(axis=1)


def _rolling_beta(panel: pd.DataFrame, window: int) -> pd.DataFrame:
    mkt = _market(panel)
    cov = panel.rolling(window, min_periods=window).cov(mkt)
    var = mkt.rolling(window, min_periods=window).var()
    return cov.div(var, axis=0)


def _rolling_resid_vol(panel: pd.DataFrame, window: int) -> pd.DataFrame:
    """Standard deviation of the residual from a rolling one-factor regression."""
    mkt = _market(panel)
    beta = _rolling_beta(panel, window)
    var_p = panel.rolling(window, min_periods=window).var()
    var_m = mkt.rolling(window, min_periods=window).var()
    resid_var = var_p.sub(beta.pow(2).mul(var_m, axis=0))
    return np.sqrt(resid_var.clip(lower=0.0))


# --------------------------------------------------------------------------
# signal definitions
# --------------------------------------------------------------------------


def mom_12_1(panel: pd.DataFrame) -> pd.DataFrame:
    return _cum_return(panel, YEAR - 1, MONTH)


def mom_6_1(panel: pd.DataFrame) -> pd.DataFrame:
    return _cum_return(panel, 6 * MONTH - 1, MONTH)


def mom_3_1(panel: pd.DataFrame) -> pd.DataFrame:
    return _cum_return(panel, 3 * MONTH - 1, MONTH)


def rev_1m(panel: pd.DataFrame) -> pd.DataFrame:
    return -_cum_return(panel, MONTH - 1, 0)


def rev_1w(panel: pd.DataFrame) -> pd.DataFrame:
    return -_cum_return(panel, 4, 0)


def rev_lt(panel: pd.DataFrame) -> pd.DataFrame:
    return -_cum_return(panel, 5 * YEAR - 1, YEAR)


def lowvol(panel: pd.DataFrame) -> pd.DataFrame:
    return -panel.rolling(3 * MONTH, min_periods=3 * MONTH).std()


def lowbeta(panel: pd.DataFrame) -> pd.DataFrame:
    return -_rolling_beta(panel, YEAR)


def ivol(panel: pd.DataFrame) -> pd.DataFrame:
    return -_rolling_resid_vol(panel, 3 * MONTH)


def neg_skew(panel: pd.DataFrame) -> pd.DataFrame:
    return -panel.rolling(YEAR, min_periods=YEAR).skew()


def maxret(panel: pd.DataFrame) -> pd.DataFrame:
    return -panel.rolling(MONTH, min_periods=MONTH).max()


def tsmom(panel: pd.DataFrame) -> pd.DataFrame:
    return np.sign(_cum_return(panel, YEAR - 1, 0))


def vol_scaled_mom(panel: pd.DataFrame) -> pd.DataFrame:
    vol = panel.rolling(3 * MONTH, min_periods=3 * MONTH).std()
    return mom_12_1(panel).div(vol.replace(0.0, np.nan))


def mom_accel(panel: pd.DataFrame) -> pd.DataFrame:
    """Recent momentum minus older momentum, an acceleration measure."""
    return _cum_return(panel, 3 * MONTH - 1, MONTH) - _cum_return(panel, YEAR - 1, 3 * MONTH)


def neg_corr(panel: pd.DataFrame) -> pd.DataFrame:
    """Negative correlation with the equal-weighted universe.

    A cheap stand-in for the average pairwise correlation used by Asness,
    Frazzini and Pedersen (2020). It captures the same idea, that low-correlation
    assets earn a premium, at a fraction of the cost of a rolling correlation
    matrix.
    """
    mkt = _market(panel)
    return -panel.rolling(YEAR, min_periods=YEAR).corr(mkt)


@dataclass(frozen=True)
class SignalSpec:
    name: str
    fn: Callable[[pd.DataFrame], pd.DataFrame]
    family: str
    warmup: int
    reference: str
    note: str = ""
    tags: tuple[str, ...] = field(default_factory=tuple)


SIGNAL_SPECS: tuple[SignalSpec, ...] = (
    SignalSpec("mom_12_1", mom_12_1, "momentum", YEAR, "Jegadeesh and Titman (1993)",
               "Twelve-month return skipping the most recent month."),
    SignalSpec("mom_6_1", mom_6_1, "momentum", 6 * MONTH, "Jegadeesh and Titman (1993)",
               "Six-month return skipping the most recent month."),
    SignalSpec("mom_3_1", mom_3_1, "momentum", 3 * MONTH, "Jegadeesh and Titman (1993)",
               "Three-month return skipping the most recent month."),
    SignalSpec("mom_accel", mom_accel, "momentum", YEAR, "Ardila-Alvarez et al. (2016)",
               "Recent momentum minus older momentum."),
    SignalSpec("vol_scaled_mom", vol_scaled_mom, "momentum", YEAR, "Barroso and Santa-Clara (2015)",
               "Momentum divided by trailing volatility."),
    SignalSpec("tsmom", tsmom, "momentum", YEAR, "Moskowitz, Ooi and Pedersen (2012)",
               "Sign of the trailing twelve-month return."),
    SignalSpec("rev_1w", rev_1w, "reversal", 5, "Lehmann (1990)",
               "Negative of the trailing one-week return."),
    SignalSpec("rev_1m", rev_1m, "reversal", MONTH, "Jegadeesh (1990)",
               "Negative of the trailing one-month return."),
    SignalSpec("rev_lt", rev_lt, "reversal", 5 * YEAR, "De Bondt and Thaler (1985)",
               "Negative of the return from five years ago to one year ago."),
    SignalSpec("lowvol", lowvol, "risk", 3 * MONTH, "Ang, Hodrick, Xing and Zhang (2006)",
               "Negative of trailing three-month total volatility."),
    SignalSpec("ivol", ivol, "risk", 3 * MONTH, "Ang, Hodrick, Xing and Zhang (2006)",
               "Negative of trailing residual volatility from a one-factor model."),
    SignalSpec("lowbeta", lowbeta, "risk", YEAR, "Frazzini and Pedersen (2014)",
               "Negative of trailing one-year market beta."),
    SignalSpec("neg_corr", neg_corr, "risk", YEAR, "Asness, Frazzini and Pedersen (2020)",
               "Negative of trailing correlation with the equal-weighted universe."),
    SignalSpec("neg_skew", neg_skew, "tail", YEAR, "Boyer, Mitton and Vorkink (2010)",
               "Negative of trailing one-year return skewness."),
    SignalSpec("maxret", maxret, "tail", MONTH, "Bali, Cakici and Whitelaw (2011)",
               "Negative of the largest daily return in the trailing month."),
)

SIGNAL_NAMES: tuple[str, ...] = tuple(spec.name for spec in SIGNAL_SPECS)
SPEC_BY_NAME: dict[str, SignalSpec] = {spec.name: spec for spec in SIGNAL_SPECS}


def build_signals(panel: pd.DataFrame, names: tuple[str, ...] | None = None) -> dict[str, pd.DataFrame]:
    """Compute every requested signal on ``panel``.

    Returns a mapping from signal name to a DataFrame of raw signal values. Raw
    values are not comparable across signals; :mod:`nra.portfolio` converts each
    to a cross-sectional rank before use.
    """
    chosen = names or SIGNAL_NAMES
    out: dict[str, pd.DataFrame] = {}
    for name in chosen:
        spec = SPEC_BY_NAME[name]
        values = spec.fn(panel)
        out[name] = values.reindex(index=panel.index, columns=panel.columns)
    return out


def signal_table() -> pd.DataFrame:
    """A documentation table of the signal library, used in the README."""
    return pd.DataFrame(
        [
            {
                "signal": s.name,
                "family": s.family,
                "warmup_days": s.warmup,
                "reference": s.reference,
                "definition": s.note,
            }
            for s in SIGNAL_SPECS
        ]
    ).set_index("signal")


__all__ = ["SIGNAL_SPECS", "SIGNAL_NAMES", "SPEC_BY_NAME", "SignalSpec", "build_signals", "signal_table"]
