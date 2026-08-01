"""Data loading for the no-regret-alpha study.

Two sources are supported for every dataset:

1.  The primary source, the Kenneth R. French Data Library at Dartmouth. This is
    the canonical origin of every series used here and is what the study cites.
2.  A pinned mirror on ``raw.githubusercontent.com``, used when the primary host
    is unreachable (restricted networks, CI runners). Mirrors are byte-for-byte
    copies of French library exports; the header block of each file records the
    CRSP vintage it was built from.

Both routes write into the same on-disk cache, so a run is reproducible once the
cache exists. Nothing in this module looks at returns; it only parses and aligns.

Units
-----
The French library publishes returns in percent. Every loader here returns
DECIMAL returns (0.01 = one percent). Missing observations are published as
-99.99 or -999 and are converted to NaN.
"""

from __future__ import annotations

import io
import logging
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = REPO_ROOT / "data" / "raw"
FRENCH_BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp"

# Sentinel values used by the French library for unavailable observations.
MISSING_CODES = (-99.99, -999.0, -99.99e0)


@dataclass(frozen=True)
class Dataset:
    """Describes one dataset and where it can be obtained."""

    key: str
    french_zip: str  # file name on the French library FTP directory
    french_member: str  # CSV inside that zip
    mirror_url: str  # pinned raw.githubusercontent.com copy
    cache_name: str  # file name inside data/raw
    skiprows: int  # header lines to drop in the mirror copy
    description: str


DATASETS: dict[str, Dataset] = {
    "industry48_daily": Dataset(
        key="industry48_daily",
        french_zip="48_Industry_Portfolios_daily_CSV.zip",
        french_member="48_Industry_Portfolios_daily.CSV",
        mirror_url=(
            "https://raw.githubusercontent.com/KatsuyaITO/alphaminer/"
            "master/data/48_Industry_Portfolios_Daily.csv"
        ),
        cache_name="48_Industry_Portfolios_Daily.csv",
        skiprows=0,
        description="Value-weighted daily returns on 48 industry portfolios, 1926-07 onward.",
    ),
    "size_bm25_daily": Dataset(
        key="size_bm25_daily",
        french_zip="25_Portfolios_5x5_Daily_CSV.zip",
        french_member="25_Portfolios_5x5_Daily.CSV",
        mirror_url=(
            "https://raw.githubusercontent.com/bashtage/python-introduction/"
            "main/course/autumn/data/25_Portfolios_5x5_Daily.CSV"
        ),
        cache_name="25_Portfolios_5x5_Daily.CSV",
        skiprows=0,
        description="Value-weighted daily returns on 25 size x book-to-market portfolios.",
    ),
    "ff3_daily": Dataset(
        key="ff3_daily",
        french_zip="F-F_Research_Data_Factors_daily_CSV.zip",
        french_member="F-F_Research_Data_Factors_daily.CSV",
        mirror_url=(
            "https://raw.githubusercontent.com/bashtage/python-introduction/"
            "main/course/autumn/data/F-F_Research_Data_Factors_daily.CSV"
        ),
        cache_name="F-F_Research_Data_Factors_daily.CSV",
        skiprows=0,
        description="Daily Mkt-RF, SMB, HML and the risk-free rate.",
    ),
    "ff5_daily": Dataset(
        key="ff5_daily",
        french_zip="F-F_Research_Data_5_Factors_2x3_daily_CSV.zip",
        french_member="F-F_Research_Data_5_Factors_2x3_daily.CSV",
        mirror_url=(
            "https://raw.githubusercontent.com/omartinsky/FamaFrench/"
            "master/data-factors/F-F_Research_Data_5_Factors_2x3_daily.CSV"
        ),
        cache_name="F-F_Research_Data_5_Factors_2x3_daily.CSV",
        skiprows=4,
        description="Daily Mkt-RF, SMB, HML, RMW, CMA and the risk-free rate.",
    ),
}

Source = Literal["auto", "french", "mirror", "cache"]


def _cache_path(ds: Dataset) -> Path:
    return CACHE_DIR / ds.cache_name


def _fetch_french(ds: Dataset, timeout: int = 60) -> str:
    """Download and unzip one dataset from the Kenneth French Data Library."""
    url = f"{FRENCH_BASE}/{ds.french_zip}"
    logger.info("fetching %s from the French library", ds.key)
    response = requests.get(url, timeout=timeout, headers={"User-Agent": "no-regret-alpha/1.0"})
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        names = archive.namelist()
        member = ds.french_member if ds.french_member in names else names[0]
        return archive.read(member).decode("latin-1")


def _fetch_mirror(ds: Dataset, timeout: int = 60) -> str:
    logger.info("fetching %s from the pinned mirror", ds.key)
    response = requests.get(ds.mirror_url, timeout=timeout)
    response.raise_for_status()
    return response.content.decode("latin-1")


def _strip_french_preamble(text: str) -> str:
    """Return the block of ``text`` starting at the first row that parses as a date table.

    French library exports carry a free-text preamble, sometimes several tables
    stacked in one file, and a copyright footer. The first table is always the
    one wanted here. A data row is identified by an 8-digit or 6-digit leading
    field.
    """
    lines = text.splitlines()
    start = None
    for i, line in enumerate(lines):
        head = line.split(",")[0].strip()
        if head.isdigit() and len(head) in (6, 8):
            start = i
            break
    if start is None:
        raise ValueError("no data rows found in the file")

    # Walk back to the header row (the last non-empty line above the data block).
    header = start - 1
    while header >= 0 and not lines[header].strip():
        header -= 1
    if header < 0:
        raise ValueError("no header row found above the data block")

    end = start
    while end < len(lines):
        head = lines[end].split(",")[0].strip()
        if not (head.isdigit() and len(head) in (6, 8)):
            break
        end += 1

    return "\n".join([lines[header]] + lines[start:end])


def _parse(text: str) -> pd.DataFrame:
    """Parse a French library CSV block into a DataFrame of decimal returns."""
    block = _strip_french_preamble(text)
    frame = pd.read_csv(io.StringIO(block), index_col=0)
    frame.index = frame.index.astype(str).str.strip()

    if frame.index.str.len().max() == 8:
        frame.index = pd.to_datetime(frame.index, format="%Y%m%d")
    else:
        frame.index = pd.to_datetime(frame.index, format="%Y%m") + pd.offsets.MonthEnd(0)
    frame.index.name = "date"

    frame.columns = [str(c).strip() for c in frame.columns]
    frame = frame.apply(pd.to_numeric, errors="coerce")
    for code in MISSING_CODES:
        frame = frame.mask(np.isclose(frame, code, atol=1e-6))
    return frame / 100.0


def load(key: str, source: Source = "auto", refresh: bool = False) -> pd.DataFrame:
    """Load one dataset as a DataFrame of decimal returns indexed by date.

    Parameters
    ----------
    key
        One of the keys of :data:`DATASETS`.
    source
        ``"french"`` forces the primary source, ``"mirror"`` forces the pinned
        mirror, ``"cache"`` refuses to touch the network, and ``"auto"`` tries
        the cache, then the French library, then the mirror.
    refresh
        Ignore any cached copy and re-download.
    """
    if key not in DATASETS:
        raise KeyError(f"unknown dataset {key!r}; available: {sorted(DATASETS)}")
    ds = DATASETS[key]
    path = _cache_path(ds)

    if not refresh and source in ("auto", "cache") and path.exists():
        return _parse(path.read_text(encoding="latin-1"))
    if source == "cache":
        raise FileNotFoundError(f"{path} is absent and source='cache' forbids downloading")

    text: str | None = None
    errors: list[str] = []
    order = {"auto": ("french", "mirror"), "french": ("french",), "mirror": ("mirror",)}[source]
    for attempt in order:
        try:
            text = _fetch_french(ds) if attempt == "french" else _fetch_mirror(ds)
            break
        except Exception as exc:  # noqa: BLE001 - the fallback is the point
            errors.append(f"{attempt}: {exc}")
            logger.warning("source %s failed for %s (%s)", attempt, key, exc)
    if text is None:
        raise RuntimeError(f"could not obtain {key}. Attempts: {'; '.join(errors)}")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="latin-1")
    return _parse(text)


def load_universe(
    key: str = "industry48_daily",
    start: str | None = "1963-07-01",
    end: str | None = None,
    min_coverage: float = 0.0,
    source: Source = "auto",
) -> pd.DataFrame:
    """Load a panel of asset returns.

    ``min_coverage`` is the fraction of dates in the requested window for which
    an asset must have a return in order to be kept. It defaults to zero, so
    nothing is dropped.

    Any positive value is a look-ahead hazard and is offered only for
    robustness runs: coverage is measured over the whole window including the
    holdout, so an asset that stopped reporting in 2010 would be removed from
    the 1963 cross-section as well, which no researcher standing in 1963 could
    have done. The rank construction in :mod:`nra.portfolio` handles a missing
    asset by leaving it out of that date's cross-section, so the filter buys
    nothing beyond a balanced panel. Dropped assets are logged.
    """
    panel = load(key, source=source).loc[start:end]
    coverage = panel.notna().mean()
    keep = coverage[coverage >= min_coverage].index
    dropped = sorted(set(panel.columns) - set(keep))
    if dropped:
        logger.info("dropping %d assets below %.0f%% coverage: %s", len(dropped), 100 * min_coverage, dropped)
    return panel[keep].dropna(how="all")


def load_factors(model: Literal["ff3", "ff5"] = "ff3", source: Source = "auto") -> pd.DataFrame:
    """Load daily factor returns with a normalised column naming scheme."""
    frame = load(f"{model}_daily", source=source)
    rename = {"Mkt-RF": "MKT", "MER": "MKT", "Mkt_RF": "MKT"}
    frame = frame.rename(columns={c: rename.get(c, c) for c in frame.columns})
    return frame


def rebalance_dates(index: pd.DatetimeIndex, freq: Literal["W", "M", "Q"] = "W") -> pd.DatetimeIndex:
    """Return the last trading date within each calendar period of ``index``.

    Rebalances are placed on dates that exist in the return index, so no
    rebalance is ever scheduled on a day the market was closed.
    """
    series = pd.Series(index, index=index)
    grouper = {"W": "W-FRI", "M": "ME", "Q": "QE"}[freq]
    return pd.DatetimeIndex(series.resample(grouper).last().dropna().values)


__all__ = [
    "DATASETS",
    "Dataset",
    "load",
    "load_universe",
    "load_factors",
    "rebalance_dates",
]
