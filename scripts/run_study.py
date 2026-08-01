#!/usr/bin/env python3
"""Run the whole study and write every table and figure used in the README.

    python scripts/run_study.py                 # primary configuration
    python scripts/run_study.py --quick         # skip the placebo, for a fast check
    python scripts/run_study.py --rebalance W   # a robustness variant

Outputs land in ``results/tables`` as CSV and ``results/figures`` as PNG. The run
is deterministic: the only randomness is the placebo shuffle, which is seeded.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nra import data, learners, plots, portfolio, regret, signals, stats, study  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"

ONLINE = {"ftl", "hedge", "adahedge", "fixedshare", "ogd"}
FITTED = {"roll_mean", "roll_sharpe", "roll_topk", "roll_mv"}
STATIC = {"uniform", "mom_family", "mom_12_1_only"}
ORACLE = {"oracle_fixed", "oracle_shift"}

logger = logging.getLogger("run_study")


def signal_standalone_table(sd: study.StudyData) -> pd.DataFrame:
    """Sharpe of each signal traded alone, gross and net."""
    rows = {}
    for name, sig in sd.signals.items():
        w = portfolio.signal_weights(sig, sd.rebalance_dates)
        result = portfolio.backtest_weights(w, sd.panel, cost_bps=sd.config.cost_bps)
        active = w.abs().sum(axis=1) > 0
        start = active[active].index.min()
        gross = result.gross.loc[start:]
        net = result.net.loc[start:]
        years = max((net.index[-1] - net.index[0]).days / 365.25, 1e-9)
        rows[name] = {
            "family": signals.SPEC_BY_NAME[name].family,
            "gross_sharpe": stats.sharpe(gross),
            "net_sharpe": stats.sharpe(net),
            "ann_return_net": stats.annualised_return(net),
            "ann_vol": stats.annualised_vol(net),
            "max_drawdown": stats.max_drawdown(net),
            "ann_turnover": float(result.turnover.loc[start:].sum() / years),
            "reference": signals.SPEC_BY_NAME[name].reference,
        }
    return pd.DataFrame(rows).T


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebalance", default="M", choices=["W", "M", "Q"])
    parser.add_argument("--cost-bps", type=float, default=10.0)
    parser.add_argument("--learner-loss", default="gross", choices=["gross", "net"])
    parser.add_argument("--k-shift", type=int, default=20)
    parser.add_argument("--placebo-draws", type=int, default=40)
    parser.add_argument("--quick", action="store_true", help="skip the placebo experiment")
    parser.add_argument("--suffix", default="", help="appended to every output file name")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    tag = args.suffix or (f"_{args.rebalance}" if args.rebalance != "M" else "")
    started = time.time()

    window = {"W": 156, "M": 36, "Q": 12}[args.rebalance]
    config = study.StudyConfig(
        rebalance=args.rebalance,
        cost_bps=args.cost_bps,
        learner_loss=args.learner_loss,
        baseline_window=window,
        k_shift=args.k_shift,
    )

    print(f"[1/8] building signals and one book per signal ({args.rebalance} rebalance)")
    sd = study.prepare(config)
    print(f"      {len(sd.expert_names)} signals, {sd.losses.shape[0]} complete rounds, "
          f"{sd.loss_index.min():%Y-%m} to {sd.loss_index.max():%Y-%m}")

    print("[2/8] signal-by-signal performance")
    standalone = signal_standalone_table(sd)
    standalone.to_csv(TABLES / f"signal_standalone{tag}.csv")

    print("[3/8] running combination rules")
    runs = study.add_reference_books(sd, study.run_all(sd))

    print("[4/8] evaluating on the development sample and the holdout")
    factors = data.load_factors("ff3")
    dev = study.evaluate(runs, sd, factors, (study.DEV_START, study.DEV_END), "dev")
    hold = study.evaluate(runs, sd, factors, (study.HOLDOUT_START, study.HOLDOUT_END), "holdout")
    dev.to_csv(TABLES / f"performance_dev{tag}.csv")
    hold.to_csv(TABLES / f"performance_holdout{tag}.csv")

    headline = pd.DataFrame({"dev": dev["sharpe"], "holdout": hold["sharpe"]})
    headline["decay"] = headline["holdout"] - headline["dev"]
    headline["group"] = [
        "online learner" if i in ONLINE
        else "fitted baseline" if i in FITTED
        else "hindsight oracle" if i in ORACLE
        else "static benchmark"
        for i in headline.index
    ]
    headline["mean_leverage"] = 1.0 / hold["pre_netting_gross"]
    headline.to_csv(TABLES / f"headline{tag}.csv")

    print("[5/8] regret diagnostics")
    reg = study.regret_table(runs)
    reg.to_csv(TABLES / f"regret{tag}.csv")
    rotation = regret.rotation_summary(sd.losses, sd.loss_index, max_k=40)
    rotation.to_csv(TABLES / f"rotation{tag}.csv")

    print("[6/8] cost sensitivity and multiple-testing corrections")
    curve = study.cost_curve(runs, sd, (study.HOLDOUT_START, study.HOLDOUT_END))
    curve.to_csv(TABLES / f"cost_curve{tag}.csv")
    study.breakeven_cost(curve).to_csv(TABLES / f"breakeven{tag}.csv")

    trials = pd.DataFrame(
        {k: v.backtest.net for k, v in runs.items() if not k.startswith("oracle")}
    ).loc[study.HOLDOUT_START : study.HOLDOUT_END]
    pbo_rules = stats.probability_of_backtest_overfitting(trials, n_splits=10)
    pbo_signals = stats.probability_of_backtest_overfitting(
        sd.daily_signal_net.loc[study.HOLDOUT_START : study.HOLDOUT_END], n_splits=10
    )

    # The deflation must be against the trials that were actually run, not a
    # flattering subset. That means the fifteen signals, the ten implementable
    # combination rules, and the three robustness configurations (weekly,
    # quarterly, net-loss) that this repository also reports.
    trial_series = {c: sd.daily_signal_net[c] for c in sd.daily_signal_net.columns}
    trial_series.update({k: v.backtest.net for k, v in runs.items() if k not in ORACLE})
    trial_sr = np.array(
        [
            stats.sharpe(s.loc[study.HOLDOUT_START :].dropna()) / np.sqrt(252)
            for s in trial_series.values()
        ]
    )
    var_trial_sr = float(np.nanvar(trial_sr, ddof=1))
    n_trials = len(trial_series) + 3 * len(runs)

    deflated = {}
    for name in ("adahedge", "hedge", "roll_mean", "uniform", "mom_family"):
        series = runs[name].backtest.net.loc[study.HOLDOUT_START : study.HOLDOUT_END].dropna()
        deflated[name] = stats.deflated_sharpe_ratio(
            series, n_trials=n_trials, variance_of_trial_sr=var_trial_sr
        )
    pd.DataFrame(deflated).T.to_csv(TABLES / f"deflated_sharpe{tag}.csv")

    print("[6a/8] Fixed Share learning-rate sweep, development sample")
    fs_rows = []
    base_eta = learners.Hedge.theoretical_eta(
        len(sd.expert_names),
        int(((sd.loss_index >= study.DEV_START) & (sd.loss_index <= study.DEV_END)).sum()),
        float(np.percentile(sd.losses, 99.5) - np.percentile(sd.losses, 0.5)),
    )
    for mult in (1, 3, 10, 30, 100):
        for alpha in (0.005, 0.02, 0.05, 0.15):
            fs = learners.FixedShare(len(sd.expert_names), eta=base_eta * mult, alpha=alpha)
            alloc = fs.run(sd.losses)
            frame = pd.DataFrame(alloc, index=sd.loss_index, columns=sd.expert_names)
            book = portfolio.combine_weights(sd.weights, frame)
            result = portfolio.backtest_weights(book, sd.panel, cost_bps=args.cost_bps)
            safe = np.clip(alloc, 1e-15, 1.0)
            breadth = float(np.exp(-(safe * np.log(safe)).sum(axis=1)).mean())
            fs_rows.append({
                "eta_multiple": mult, "alpha": alpha, "mean_effective_signals": breadth,
                "dev_sharpe": stats.sharpe(result.net.loc[study.DEV_START : study.DEV_END]),
                "holdout_sharpe": stats.sharpe(result.net.loc[study.HOLDOUT_START :]),
            })
    fs_sweep = pd.DataFrame(fs_rows)
    fs_sweep.to_csv(TABLES / f"fixedshare_sweep{tag}.csv", index=False)

    print("[6b/8] bootstrap inference on the differences that the claims rest on")
    holdout_net = {
        k: v.backtest.net.loc[study.HOLDOUT_START : study.HOLDOUT_END] for k, v in runs.items()
    }
    dev_net = {k: v.backtest.net.loc[study.DEV_START : study.DEV_END] for k, v in runs.items()}
    comparisons = [
        ("hedge", "roll_mean"), ("adahedge", "roll_mean"), ("hedge", "uniform"),
        ("adahedge", "uniform"), ("hedge", "mom_family"), ("adahedge", "mom_family"),
        ("mom_family", "roll_mean"), ("mom_family", "uniform"),
    ]
    sig_rows = []
    for a, b in comparisons:
        if a not in runs or b not in runs:
            continue
        test = stats.sharpe_difference_test(holdout_net[a], holdout_net[b], n_draws=2000, seed=1)
        dev_test = stats.sharpe_difference_test(dev_net[a], dev_net[b], n_draws=2000, seed=1)
        sig_rows.append({
            "a": a, "b": b,
            "holdout_diff": test["difference"], "holdout_se": test["bootstrap_se"],
            "holdout_t": test["t"], "holdout_p": test["p_two_sided"],
            "dev_diff": dev_test["difference"],
        })
    significance = pd.DataFrame(sig_rows)
    significance.to_csv(TABLES / f"significance{tag}.csv", index=False)

    placebo = None
    if not args.quick:
        print(f"[7/8] rotation placebo, {args.placebo_draws} shuffled draws")
        placebo = regret.rotation_placebo(
            sd.losses, max_k=40, n_draws=args.placebo_draws, seed=config.seed
        )
        placebo.to_csv(TABLES / f"rotation_placebo{tag}.csv")
    else:
        print("[7/8] rotation placebo skipped")

    print("[8/8] figures")
    holdout_slice = slice(study.HOLDOUT_START, study.HOLDOUT_END)
    plots.equity_curves(
        {
            "adahedge": runs["adahedge"].backtest.net.loc[holdout_slice],
            "mom_family": runs["mom_family"].backtest.net.loc[holdout_slice],
            "roll_mean": runs["roll_mean"].backtest.net.loc[holdout_slice],
            "uniform": runs["uniform"].backtest.net.loc[holdout_slice],
        },
        FIGURES / f"equity_holdout{tag}.png",
        "AdaHedge tracked a static momentum blend; the fitted rule did not keep up",
        (
            "Net of 10 bp one-way cost. Holdout only: every choice "
            "in the pipeline was frozen at the end of 1999."
        ),
    )
    plots.dev_holdout_scatter(
        headline.drop(index=[i for i in ("oracle_shift",) if i in headline.index]),
        FIGURES / f"dev_vs_holdout{tag}.png",
        groups=dict(zip(headline.index, headline["group"], strict=True)),
    )
    plots.regret_paths(
        {
            "adahedge": runs["adahedge"].diagnostics.regret_vs_best_fixed,
            "hedge": runs["hedge"].diagnostics.regret_vs_best_fixed,
            "roll_mean": runs["roll_mean"].diagnostics.regret_vs_best_fixed,
            "uniform": runs["uniform"].diagnostics.regret_vs_best_fixed,
        },
        runs["adahedge"].diagnostics.theoretical_bound,
        FIGURES / f"regret{tag}.png",
    )
    plots.allocation_heatmap(
        runs["adahedge"].allocations,
        FIGURES / f"allocations_adahedge{tag}.png",
        "AdaHedge concentrated on the momentum family and rotated inside it",
    )
    plots.cost_curves(
        curve,
        FIGURES / f"cost_curve{tag}.png",
        keep=["adahedge", "mom_family", "roll_mean", "uniform"],
    )
    plots.signal_performance_bar(standalone, FIGURES / f"signal_performance{tag}.png")
    if placebo is not None:
        plots.rotation_placebo_plot(placebo, FIGURES / f"rotation_placebo{tag}.png")

    manifest = {
        "config": vars(args),
        "universe_assets": int(sd.panel.shape[1]),
        "daily_observations": int(sd.panel.shape[0]),
        "rounds": int(sd.losses.shape[0]),
        "sample": [str(sd.loss_index.min().date()), str(sd.loss_index.max().date())],
        "n_trials_for_deflation": int(n_trials),
        "variance_of_trial_sharpe": var_trial_sr,
        "pbo_over_combination_rules": pbo_rules,
        "pbo_over_signals": pbo_signals,
        "factor_coverage_holdout": float(hold["ff_coverage"].iloc[0]),
        "factor_window_holdout": [str(hold.get("ff_start", pd.Series(["NA"])).iloc[0]),
                                  str(hold.get("ff_end", pd.Series(["NA"])).iloc[0])],
        "roll_mv_degenerate": bool(window <= len(sd.expert_names)),
        "deflated_sharpe": {k: {kk: float(vv) for kk, vv in v.items()} for k, v in deflated.items()},
        "runtime_seconds": round(time.time() - started, 1),
    }
    (TABLES / f"manifest{tag}.json").write_text(json.dumps(manifest, indent=2))

    print("\n" + "=" * 78)
    print("HEADLINE: Sharpe ratio by combination rule")
    print("=" * 78)
    print(headline.sort_values("holdout", ascending=False).round(3).to_string())
    print("\nSIGNIFICANCE of the differences the claims rest on (holdout, block bootstrap)")
    print(significance.round(3).to_string(index=False))
    print(f"\nPBO over combination rules: {pbo_rules['pbo']:.3f}")
    print(f"PBO over signals:           {pbo_signals['pbo']:.3f}")
    print(f"Deflated Sharpe, adahedge:  {deflated['adahedge']['dsr']:.3f} "
          f"(needs to beat an expected maximum of "
          f"{deflated['adahedge']['expected_max_sr_annual']:.3f} from {n_trials} trials)")
    print(f"\nwritten to {TABLES} and {FIGURES} in {manifest['runtime_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
