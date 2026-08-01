"""Figures for the study.

Chart conventions follow one rule throughout: colour carries identity and
nothing else, so a series keeps its colour whatever else is on the chart, and
every series is direct-labelled as well as legended so identity never depends on
colour alone. Categorical hues are taken in a fixed validated order. Magnitude is
encoded with a single-hue sequential ramp rather than a rainbow.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SOFT = "#52514e"
GRID = "#e3e2df"

# Validated categorical order. Adjacent pairs clear the CVD and normal-vision
# gates on this surface; the first three also clear the all-pairs gates.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]

SEQUENTIAL = LinearSegmentedColormap.from_list(
    "nra_blue", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
)

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK_SOFT,
        "axes.titlecolor": INK,
        "text.color": INK,
        "xtick.color": INK_SOFT,
        "ytick.color": INK_SOFT,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "semibold",
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "legend.frameon": False,
    }
)


def _style(ax: plt.Axes, title: str, subtitle: str = "", ylabel: str = "") -> None:
    ax.set_title(title, loc="left", pad=26 if subtitle else 10)
    if subtitle:
        ax.text(0.0, 1.035, subtitle, transform=ax.transAxes, fontsize=9, color=INK_SOFT,
                va="bottom")
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", alpha=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _spread(values: list[float], min_gap: float) -> list[float]:
    """Nudge labels apart while preserving their order, so none overlap."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    placed = list(values)
    for rank, i in enumerate(order):
        if rank == 0:
            continue
        previous = placed[order[rank - 1]]
        if placed[i] - previous < min_gap:
            placed[i] = previous + min_gap
    return placed


def _label_ends(ax: plt.Axes, series_by_name: dict[str, tuple[pd.Series, str]]) -> None:
    """Direct-label several lines at their right ends without overlapping.

    Direct labels are the relief the palette requires: three of the categorical
    slots sit below 3:1 contrast on this surface, so identity must stay readable
    without relying on the colour alone. Labels are spread in display space, so
    the minimum gap is a real number of pixels rather than a guess in data units.
    """
    entries = [(n, s, c) for n, (s, c) in series_by_name.items() if not s.empty]
    if not entries:
        return
    ax.figure.canvas.draw()
    points = [ax.transData.transform((matplotlib.dates.date2num(s.index[-1])
                                      if isinstance(s.index, pd.DatetimeIndex)
                                      else s.index[-1], float(s.iloc[-1])))
              for _, s, _ in entries]
    display_y = [p[1] for p in points]
    spread = _spread(display_y, 13.0)
    for (name, s, colour), y0, y1 in zip(entries, display_y, spread, strict=True):
        ax.annotate(
            name,
            xy=(s.index[-1], float(s.iloc[-1])),
            xytext=(8, y1 - y0),
            textcoords="offset points",
            color=colour,
            fontsize=9,
            va="center",
            fontweight="medium",
            annotation_clip=False,
        )


def _label_last(ax: plt.Axes, series: pd.Series, colour: str, text: str, dy: int = 0) -> None:
    """Direct-label a single line at its right end."""
    if series.empty:
        return
    ax.annotate(
        text,
        xy=(series.index[-1], series.iloc[-1]),
        xytext=(8, dy),
        textcoords="offset points",
        color=colour,
        fontsize=9,
        va="center",
        fontweight="medium",
        annotation_clip=False,
    )


def equity_curves(
    curves: dict[str, pd.Series], path: Path, title: str, subtitle: str = ""
) -> Path:
    """Cumulative net return of a small set of strategies."""
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    labelled: dict[str, tuple[pd.Series, str]] = {}
    for i, (name, series) in enumerate(curves.items()):
        growth = (1.0 + series.fillna(0.0)).cumprod()
        colour = SERIES[i % len(SERIES)]
        ax.plot(growth.index, growth.to_numpy(), color=colour, linewidth=2.0, label=name)
        labelled[name] = (growth, colour)
    ax.axhline(1.0, color=GRID, linewidth=1.0, zorder=0)
    ax.set_yscale("log")
    ax.set_yticks([0.8, 1.0, 1.5, 2.0, 3.0])
    ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    _style(ax, title, subtitle, "growth of one unit of gross book, log scale")
    ax.legend(loc="upper left", ncol=2, fontsize=9)
    _label_ends(ax, labelled)
    fig.savefig(path)
    plt.close(fig)
    return path


def dev_holdout_scatter(table: pd.DataFrame, path: Path, groups: dict[str, str]) -> Path:
    """Development Sharpe against holdout Sharpe, one point per rule."""
    fig, ax = plt.subplots(figsize=(7.4, 6.0))
    order = ["online learner", "fitted baseline", "static benchmark", "hindsight oracle"]
    colours = {g: SERIES[i] for i, g in enumerate(order)}
    markers = {
        "online learner": "o", "fitted baseline": "s",
        "static benchmark": "^", "hindsight oracle": "D",
    }

    lo = min(table["dev"].min(), table["holdout"].min()) - 0.15
    hi = max(table["dev"].max(), table["holdout"].max()) + 0.2
    ax.plot([lo, hi], [lo, hi], color=GRID, linewidth=1.2, zorder=0)
    ax.annotate("no decay", xy=(hi, hi), xytext=(-4, 6), textcoords="offset points",
                color=INK_SOFT, fontsize=8, ha="right")
    ax.axhline(0.0, color=GRID, linewidth=1.0, zorder=0)

    seen = set()
    for name, row in table.iterrows():
        group = groups.get(str(name), "static benchmark")
        ax.scatter(
            row["dev"], row["holdout"], s=64, color=colours[group], marker=markers[group],
            edgecolor=SURFACE, linewidth=1.5, zorder=3,
            label=group if group not in seen else None,
        )
        seen.add(group)

    # Labels are placed in display space so that clusters do not overprint. Two
    # columns are used, one either side of the cloud, and each is spread apart.
    ax.set_xlim(lo - 0.34, hi + 0.30)
    ax.figure.canvas.draw()
    midpoint = float(table["dev"].median())
    inverse = ax.transData.inverted()
    for direction in (1, -1):
        subset = table[(table["dev"] >= midpoint) if direction > 0 else (table["dev"] < midpoint)]
        if subset.empty:
            continue
        coords = [ax.transData.transform((r["dev"], r["holdout"])) for _, r in subset.iterrows()]
        # One aligned column per side, so a label never runs across another marker.
        anchor = (max(c[0] for c in coords) + 16.0) if direction > 0 else (
            min(c[0] for c in coords) - 16.0
        )
        for (name, row), point, target_y in zip(
            subset.iterrows(), coords, _spread([c[1] for c in coords], 16.0), strict=True
        ):
            x_data, y_data = inverse.transform((anchor, target_y))
            ax.plot(
                [row["dev"], x_data], [row["holdout"], y_data],
                color=GRID, linewidth=0.9, zorder=1, solid_capstyle="round",
            )
            ax.text(
                x_data, y_data, str(name), fontsize=8.5, color=INK_SOFT,
                va="center", ha="left" if direction > 0 else "right", zorder=4,
            )
            _ = point

    _style(
        ax,
        "Concentration survived the holdout; diversification and fitting did not",
        (
            "Sharpe ratio, monthly rebalance, 10 bp one-way cost. "
            "Points below the diagonal lost ground out of sample."
        ),
        "holdout Sharpe, 2000 to 2025",
    )
    ax.set_xlabel("development Sharpe, 1968 to 1999")
    ax.grid(True, axis="x", alpha=0.7)
    ax.legend(loc="upper left", fontsize=9)
    fig.savefig(path)
    plt.close(fig)
    return path


def regret_paths(
    paths: dict[str, pd.Series], bound: pd.Series, path: Path
) -> Path:
    """Cumulative regret against the best fixed signal, with the Hedge bound."""
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.plot(bound.index, bound.to_numpy(), color=INK_SOFT, linewidth=1.6, linestyle=(0, (5, 3)),
            label="Hedge bound")
    labelled: dict[str, tuple[pd.Series, str]] = {"bound": (bound, INK_SOFT)}
    for i, (name, series) in enumerate(paths.items()):
        colour = SERIES[i % len(SERIES)]
        ax.plot(series.index, series.to_numpy(), color=colour, linewidth=2.0, label=name)
        labelled[name] = (series, colour)
    ax.axhline(0.0, color=GRID, linewidth=1.2, zorder=0)
    _style(
        ax,
        "Realised regret stayed far inside the theoretical bound",
        (
            "Cumulative loss minus the cumulative loss of the best single "
            "signal chosen with hindsight. Zero means matching it."
        ),
        "cumulative regret, return units",
    )
    ax.legend(loc="upper left", ncol=2, fontsize=9)
    _label_ends(ax, labelled)
    fig.savefig(path)
    plt.close(fig)
    return path


def allocation_heatmap(allocations: pd.DataFrame, path: Path, title: str) -> Path:
    """Allocation across signals over time, as a magnitude heatmap."""
    frame = allocations.T
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    im = ax.imshow(
        frame.to_numpy(),
        aspect="auto",
        cmap=SEQUENTIAL,
        vmin=0.0,
        vmax=float(np.percentile(frame.to_numpy(), 99)),
        interpolation="nearest",
        extent=(0, frame.shape[1], frame.shape[0], 0),
    )
    ax.set_yticks(np.arange(frame.shape[0]) + 0.5)
    ax.set_yticklabels(frame.index, fontsize=8.5)
    years = pd.DatetimeIndex(allocations.index).year
    ticks = [i for i in range(1, len(years)) if years[i] // 10 != years[i - 1] // 10]
    ax.set_xticks([t + 0.5 for t in ticks])
    ax.set_xticklabels([str(years[t]) for t in ticks])
    ax.grid(False)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_title(title, loc="left", pad=16)
    ax.text(0.0, 1.02, "Darker means more weight. Rows are signals, columns are rebalance dates.",
            transform=ax.transAxes, fontsize=9, color=INK_SOFT, va="bottom")
    cbar = fig.colorbar(im, ax=ax, pad=0.015, fraction=0.03)
    cbar.set_label("allocation weight", color=INK_SOFT, fontsize=9)
    cbar.outline.set_visible(False)
    fig.savefig(path)
    plt.close(fig)
    return path


def cost_curves(curve: pd.DataFrame, path: Path, keep: list[str]) -> Path:
    """Net Sharpe as a function of the assumed one-way cost."""
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    labelled: dict[str, tuple[pd.Series, str]] = {}
    for i, name in enumerate(keep):
        if name not in curve.columns:
            continue
        colour = SERIES[i % len(SERIES)]
        series = curve[name]
        ax.plot(series.index, series.to_numpy(), color=colour, linewidth=2.0, marker="o",
                markersize=5, markeredgecolor=SURFACE, markeredgewidth=1.2, label=name)
        labelled[name] = (series, colour)
    ax.axhline(0.0, color=INK_SOFT, linewidth=1.2, zorder=0)
    _style(
        ax,
        "Where each combination rule stops paying",
        (
            "Holdout Sharpe against the assumed one-way transaction "
            "cost. The crossing point is the break-even cost."
        ),
        "holdout Sharpe, 2000 to 2025",
    )
    ax.set_xlabel("assumed one-way cost, basis points")
    ax.legend(loc="lower left", fontsize=9)
    _label_ends(ax, labelled)
    fig.savefig(path)
    plt.close(fig)
    return path


def rotation_placebo_plot(table: pd.DataFrame, path: Path) -> Path:
    """Real rotation gain against the gain obtainable on shuffled data."""
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.fill_between(table.index, table["placebo_p05"], table["placebo_p95"],
                    color=SERIES[1], alpha=0.18, linewidth=0)
    ax.plot(table.index, table["placebo_mean"], color=SERIES[1], linewidth=2.0,
            linestyle=(0, (5, 3)), label="shuffled rounds, mean with 5th to 95th percentile")
    ax.plot(table.index, table["real_improvement"], color=SERIES[0], linewidth=2.2,
            label="actual data")
    _label_last(ax, table["real_improvement"], SERIES[0], "actual")
    _label_last(ax, table["placebo_mean"], SERIES[1], "shuffled")
    _style(
        ax,
        "Most of the hindsight rotation gain is hindsight",
        "Cumulative loss saved by allowing k switches between signals, measured against allowing none.",
        "loss saved, return units",
    )
    ax.set_xlabel("switches allowed, k")
    ax.legend(loc="upper left", fontsize=9)
    fig.savefig(path)
    plt.close(fig)
    return path


def signal_performance_bar(summary: pd.DataFrame, path: Path) -> Path:
    """Gross and net Sharpe of each signal on its own."""
    frame = summary.sort_values("gross_sharpe")
    y = np.arange(len(frame))
    fig, ax = plt.subplots(figsize=(7.6, 6.0))
    ax.barh(y + 0.19, frame["gross_sharpe"], height=0.34, color=SERIES[0], label="gross")
    ax.barh(y - 0.19, frame["net_sharpe"], height=0.34, color=SERIES[1], label="net of 10 bp")
    ax.axvline(0.0, color=INK_SOFT, linewidth=1.2)
    ax.set_yticks(y)
    ax.set_yticklabels(frame.index, fontsize=9)
    _style(
        ax,
        "Most published signals do not work on this universe",
        (
            "Sharpe ratio of each signal traded on its own, 1968 to 2025, monthly "
            "rebalance. Directions are as published and were never flipped."
        ),
        "",
    )
    ax.grid(True, axis="x", alpha=0.7)
    ax.grid(False, axis="y")
    ax.legend(loc="lower right", fontsize=9)
    fig.savefig(path)
    plt.close(fig)
    return path


__all__ = [
    "allocation_heatmap",
    "cost_curves",
    "dev_holdout_scatter",
    "equity_curves",
    "regret_paths",
    "rotation_placebo_plot",
    "signal_performance_bar",
]
