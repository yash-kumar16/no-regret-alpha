[![tests](https://github.com/yash-kumar16/no-regret-alpha/actions/workflows/tests.yml/badge.svg)](https://github.com/yash-kumar16/no-regret-alpha/actions/workflows/tests.yml)

# no-regret-alpha

**Combining alpha signals with online learning instead of fitting them, and
finding out how much of the difference is real.**

Fifteen published cross-sectional signals, one dollar-neutral book each, and
fourteen rules for blending those books into a single portfolio. Four estimate
their blend from a trailing window, which is what a systematic manager usually
does. Five are online learning algorithms, four of them no-regret, which estimate
nothing and instead carry a bound on how far they can fall behind the best signal
chosen with hindsight; the fifth, follow-the-leader, is included precisely
because its worst-case regret is linear. Three are static benchmarks that use no
data at all, and two are hindsight oracles that cannot be traded.

The sample is split once, at the end of 1999. Every discretionary choice is made
on the first half.

The honest summary is three sentences. Fitted combination rules were the worst
group out of sample at every rebalance frequency tested, and at the two
higher-frequency configurations the gap is statistically real. Online learners
were not distinguishable from a static equal weight over the momentum family,
which uses no learning and no data. And nothing in the study, including the best
rule, produces an alpha that survives a correction for the number of things
tried.

An independent adversarial review returned twenty-one findings against the first
version of this repository. Four changed a headline number and one overturned the
original conclusion. [`AUDIT.md`](AUDIT.md) records every finding that required a
change, the one that was rejected on evidence, and what remains a known
limitation. A second fact-checking pass over this write-up then found twenty
numerical or overstated claims in the prose, all of which are corrected here.

---

## What the data says

### 1. Fitting the combination was the thing that hurt

Sharpe ratio, monthly rebalance, net of 10 basis points one way. Development
1968-07 to 1999-12, holdout 2000-01 to 2026-04.

| rule | type | development | holdout | change |
|---|---|---:|---:|---:|
| `adahedge` | online learner | 0.53 | **0.32** | −0.21 |
| `ftl` | online learner | 0.57 | 0.30 | −0.27 |
| `hedge` | online learner | 0.68 | 0.29 | −0.40 |
| `mom_family` | static, no learning | 0.53 | 0.26 | −0.28 |
| `ogd` | online learner | 0.61 | 0.23 | −0.38 |
| `mom_12_1_only` | static, one signal | **0.97** | 0.18 | −0.80 |
| `roll_topk` | fitted baseline | 0.66 | 0.13 | −0.53 |
| `uniform` | static, equal weight | −0.07 | 0.09 | +0.15 |
| `fixedshare` | online learner | 0.12 | 0.08 | −0.04 |
| `roll_mean` | fitted baseline | 0.67 | 0.07 | −0.60 |
| `roll_mv` | fitted baseline | 0.42 | 0.05 | −0.38 |
| `roll_sharpe` | fitted baseline | 0.65 | 0.04 | −0.61 |
| `oracle_fixed` | hindsight, not tradable | 0.51 | 0.46 | −0.05 |
| `oracle_shift` | hindsight, not tradable | 1.15 | 1.46 | +0.31 |

Mean change by group: fitted baselines **−0.53**, static benchmarks **−0.31**,
online learners **−0.26**.

The Spearman rank correlation between development and holdout Sharpe across the
twelve implementable rules is **+0.09**. Development performance carried
essentially no information about holdout performance, which is the practical
content of the whole exercise. The best rule on the development sample,
`mom_12_1_only` at 0.97, finished eleventh of twelve on the holdout.

![Development against holdout Sharpe](results/figures/dev_vs_holdout.png)

### 2. The online learners did not beat a static momentum blend

Every learner that concentrated at all concentrated on the momentum family.
`fixedshare` is the exception, holding an effective breadth of 14.9 signals out
of 15, and it is also the one online learner that failed. The obvious question is
whether the learning did anything that simply holding that family would not, so
`mom_family`, an equal weight over the six signals the published taxonomy calls
momentum, is included as a mandatory benchmark. It is defined in
`nra/signals.py` by the source paper of each signal and uses no information from
the returns.

Differences in holdout Sharpe, with a stationary block bootstrap standard error.
Both series in each pair are resampled on the same block indices, so their
contemporaneous correlation is preserved; ignoring it would make every standard
error here far too wide.

| comparison | difference | bootstrap se | t | p |
|---|---:|---:|---:|---:|
| `adahedge` − `roll_mean` | +0.253 | 0.113 | **2.24** | 0.018 |
| `hedge` − `roll_mean` | +0.220 | 0.100 | **2.20** | 0.023 |
| `mom_family` − `roll_mean` | +0.190 | 0.091 | **2.09** | 0.037 |
| `adahedge` − `uniform` | +0.234 | 0.151 | 1.55 | 0.126 |
| `hedge` − `uniform` | +0.202 | 0.140 | 1.45 | 0.150 |
| `mom_family` − `uniform` | +0.171 | 0.129 | 1.33 | 0.172 |
| `adahedge` − `mom_family` | +0.063 | 0.114 | 0.55 | 0.605 |
| `hedge` − `mom_family` | +0.031 | 0.096 | 0.32 | 0.778 |

Reading down the table: the fitted rules lose to everything, at roughly two
standard errors. Nothing beats equal weight at conventional significance. And the
online learners do not beat the static momentum blend, with t statistics of 0.32
and 0.55. At quarterly rebalancing the static blend beats every learner outright.

**So the operative axis is concentration, not learning.** Rules that concentrated
survived the holdout; rules that spread weight across fifteen signals did not,
whether they spread it by fitting (`roll_mean`, `roll_sharpe`, `roll_mv`), by
construction (`uniform`), or because their learning rate was too conservative to
concentrate (`fixedshare`).

What the online learners contribute is not alpha over that static blend. It is
that they arrive at the same concentration causally, without a researcher naming
the right family in advance, and with a worst case that is bounded rather than
hoped for. Whether that is worth anything depends on whether the right family is
obvious ex ante, and momentum in 1968 was not.

![Holdout equity curves](results/figures/equity_holdout.png)

### 3. Nothing clears a multiple-testing bar

The best holdout Sharpe at the primary monthly configuration is 0.32, and the
best anywhere in the study is 0.33, from the static momentum blend at quarterly
rebalancing. Sixty-nine trials were counted: fifteen signals and twelve
implementable combination rules at the primary configuration, plus all fourteen
rules again in each of the three robustness configurations. Under the Deflated
Sharpe Ratio of Bailey and Lopez de Prado (2014), the expected maximum annualised
Sharpe from sixty-nine trials with no true edge is **0.57**, which is nearly
double anything actually achieved.

| rule | holdout Sharpe | deflated Sharpe ratio | FF3 alpha | Newey-West t |
|---|---:|---:|---:|---:|
| `adahedge` | 0.32 | 0.11 | 3.4% | 2.38 |
| `hedge` | 0.29 | 0.08 | 3.2% | 2.28 |
| `mom_family` | 0.26 | 0.06 | 2.8% | 2.10 |
| `uniform` | 0.09 | 0.01 | 2.5% | 2.07 |
| `roll_mean` | 0.07 | 0.01 | 1.7% | 1.21 |

Five of the twelve implementable rules clear `t > 2` on the factor-adjusted
alpha, and **none clears the `t > 3.0` threshold** that Harvey, Liu and Zhu
(2016) argue is appropriate once the volume of already-published factors is
accounted for. The only thing in the study that clears it is `oracle_shift` at
t = 8.13, and that is not implementable.

Note also how little of the ranking survives the factor adjustment. `uniform`
has a t of 2.07 on a Sharpe of 0.09, against `adahedge` at 2.38 on a Sharpe of
0.32, because equal weight's factor R-squared is **0.32** against `adahedge`'s
**0.10**. Most of equal weight's raw underperformance is factor exposure rather
than a worse residual, which is the kind of thing a Sharpe-only table hides.

**Probability of Backtest Overfitting**, by combinatorially symmetric cross
validation, is 0.13 over the combination rules at monthly rebalancing, 0.06 at
weekly, 0.23 when the learners are fed net returns, and 0.33 at quarterly. All
four are below the 0.5 that would mean the selection carries no information, but
they span a wide range, and the quarterly figure comes from 231 rounds, which is
thin for a procedure that enumerates every balanced split of ten blocks.

### 4. The rules that survived were also the cheapest to run

Break-even cost is the assumed one-way cost at which holdout Sharpe reaches zero.

| rule | break-even one-way cost | holdout turnover, times gross book per year |
|---|---:|---:|
| `adahedge` | 51 bp | 3.0 |
| `ftl` | 48 bp | 3.0 |
| `hedge` | 48 bp | 2.8 |
| `mom_12_1_only` | 38 bp | 2.3 |
| `ogd` | 35 bp | 3.6 |
| `mom_family` | 33 bp | 4.1 |
| `roll_topk` | 21 bp | 4.5 |
| `fixedshare` | 17 bp | 4.6 |
| `uniform` | 17 bp | 4.8 |
| `roll_mean` | 16 bp | 4.3 |
| `roll_mv` | 14 bp | 5.0 |
| `roll_sharpe` | 13 bp | 4.3 |

`fixedshare` is the entry that spoils any story of the form "online learners
tolerate cost." It is an online learner and it sits with the fitted rules,
because it never concentrated and therefore never stopped paying for the signals
that do not work.

![Break-even cost](results/figures/cost_curve.png)

One objection has to be dealt with here, because it is the first thing a careful
reader will raise. Blending several books nets their positions against each
other, so a diversified allocation starts with a smaller gross book and has to be
levered more to reach the same unit gross exposure. The multiplier is real and is
reported as `mean_leverage` in `results/tables/headline.csv`, the reciprocal of
the `pre_netting_gross` column in the performance tables: **1.08** for `adahedge`
against **2.72** for `uniform`. It is not what drives the table above. Both the
return and the cost of a book scale linearly with its size, so a constant
multiplier leaves the Sharpe ratio and the break-even cost unchanged. Re-running
the cost curve with the rescaling switched off entirely moves `adahedge`'s Sharpe
at 50 basis points by less than 0.006 and equal weight's by less than 0.05. The
ordering and the size of the gap are unaffected.

---

## The signals

Fifteen cross-sectional predictors, each from a published anomaly, each computed
from the return panel alone. No accounting or index-membership data appears
anywhere in the repository. That restriction is deliberate: point-in-time
alignment of fundamentals is the largest single source of look-ahead bias in
factor research built from public files, and avoiding the data class entirely is
more defensible than asserting an alignment nobody can check.

| signal | family | definition | source |
|---|---|---|---|
| `mom_12_1` | momentum | twelve-month return, most recent month skipped | Jegadeesh and Titman (1993) |
| `mom_6_1`, `mom_3_1` | momentum | six- and three-month versions | as above |
| `mom_accel` | momentum | recent momentum minus older momentum | Ardila-Alvarez et al. (2016) |
| `vol_scaled_mom` | momentum | momentum divided by trailing volatility | Barroso and Santa-Clara (2015) |
| `tsmom` | momentum | sign of the trailing twelve-month return | Moskowitz, Ooi and Pedersen (2012) |
| `rev_1w`, `rev_1m` | reversal | negative of the trailing week and month | Lehmann (1990), Jegadeesh (1990) |
| `rev_lt` | reversal | negative of the return from five years ago to one year ago | De Bondt and Thaler (1985) |
| `lowvol`, `ivol` | risk | negative trailing total and residual volatility | Ang, Hodrick, Xing and Zhang (2006) |
| `lowbeta` | risk | negative trailing market beta | Frazzini and Pedersen (2014) |
| `neg_corr` | risk | negative correlation with the universe | Asness, Frazzini and Pedersen (2020) |
| `neg_skew` | tail | negative trailing return skewness | Boyer, Mitton and Vorkink (2010) |
| `maxret` | tail | negative of the largest daily return last month | Bali, Cakici and Whitelaw (2011) |

**Directions are as published and were never flipped.** Eight of the fifteen have
a negative gross Sharpe on this universe, and **ten of fifteen are negative net
of costs**. Only three clear a net Sharpe of 0.4, and all three are momentum.
Leaving the losers in is the point: a combination rule that only works after they
have been removed by hand has been fitted by the researcher rather than by the
algorithm, and the researcher had hindsight.

| signal | gross SR | net SR | net return p.a. | vol | max drawdown | turnover |
|---|---:|---:|---:|---:|---:|---:|
| `vol_scaled_mom` | 0.63 | **0.53** | 2.6% | 4.9% | −23% | 2.4 |
| `mom_12_1` | 0.58 | **0.50** | 2.8% | 5.6% | −26% | 2.2 |
| `tsmom` | 0.56 | **0.46** | 2.9% | 6.3% | −15% | 3.2 |
| `mom_6_1` | 0.35 | 0.22 | 1.2% | 5.3% | −26% | 3.3 |
| `rev_lt` | 0.12 | 0.07 | 0.3% | 4.4% | −36% | 1.2 |
| `mom_3_1` | 0.21 | −0.01 | 0.0% | 5.0% | −40% | 5.3 |
| `neg_skew` | 0.10 | −0.01 | 0.0% | 3.6% | −29% | 1.9 |
| `ivol` | −0.01 | −0.10 | −0.4% | 4.1% | −31% | 1.8 |
| `lowbeta` | −0.16 | −0.18 | −1.2% | 6.7% | −67% | 0.9 |
| `neg_corr` | −0.15 | −0.19 | −0.8% | 4.3% | −55% | 0.8 |
| `lowvol` | −0.15 | −0.22 | −1.2% | 5.7% | −60% | 1.9 |
| `maxret` | −0.29 | −0.51 | −2.6% | 5.1% | −82% | 5.6 |
| `rev_1w` | −0.17 | −0.51 | −2.3% | 4.6% | −80% | 7.9 |
| `mom_accel` | −0.42 | −0.59 | −2.8% | 4.7% | −84% | 3.9 |
| `rev_1m` | −0.63 | **−0.93** | −4.6% | 5.0% | −95% | 7.6 |

![Signal performance](results/figures/signal_performance.png)

Two results are worth naming. Short-horizon reversal is strongly negative at the
industry level, meaning industry portfolios continue over one month rather than
reverse, which matches the industry momentum documented by Moskowitz and
Grinblatt (1999) and is the opposite of the stock-level effect the signal was
written for. And the low-risk anomalies, which are stock-level effects usually
attributed to leverage constraints, do not appear at all in a cross-section of
diversified industry baskets: `lowvol`, `lowbeta` and `neg_corr` are all negative
gross, before a penny of cost.

---

## Why online learning, and what was actually verified

**The problem.** At each rebalance round a researcher picks an allocation `a`
across `N` signals before seeing how those signals perform. After the round the
payoff is revealed. The usual approach fits `a` on a trailing window and applies
it forward, which assumes the joint distribution of signal returns is stable.

**Regret.** With loss `l_t` equal to the negative payoff,

```
R_T  =  sum_t <a_t, l_t>  -  min_{a in simplex} sum_t <a, l_t>
```

is the shortfall of the allocations actually used against the single best fixed
allocation chosen with full hindsight. An algorithm is no-regret when `R_T` grows
more slowly than `T`, so the per-round shortfall vanishes.

**The guarantee.** Hedge, the exponentially weighted average forecaster, attains
`R_T <= R sqrt(T ln(N) / 2)` for losses spanning a range `R`, with a learning
rate tuned to the horizon (Freund and Schapire 1997; Cesa-Bianchi and Lugosi
2006, Theorem 2.2). Nothing is assumed about the loss sequence. It may be
adversarial.

**What was verified, as distinct from what was assumed.** The bound is a theorem
and is not re-proved here. Two things are checked by computation.
`tests/test_learners.py::test_hedge_meets_its_regret_bound_against_an_adversary`
constructs the loss sequence that defeats follow-the-leader, an opponent that
punishes whichever signal currently looks best, and confirms the implementation
stays inside the bound while follow-the-leader exceeds it by more than a factor
of three. And on the real data, realised regret is measured against the bound
directly.

![Realised regret](results/figures/regret.png)

Over 694 monthly rounds, `adahedge` finished **0.30** in cumulative return units
behind the signal that turns out best over the whole sample, against a Hedge
bound of **2.56**. `ftl` finished 0.21 behind, `hedge` 0.86, and equal weight
**2.04**. The bound is loose by roughly a factor of eight, which is the expected
outcome for a worst-case guarantee evaluated on data that is not the worst case.

Two things this figure does **not** show, both of which the first version of this
write-up got wrong. Regret is measured against the signal that is best over the
whole sample, not against the running best, so negative regret at a point in time
would not mean beating every fixed signal. A separate series tracks the running
minimum, and by that harder comparator **no implementable rule ever led, at any
round**; only `oracle_shift` does, at 606 of 694. And the plotted bound is
Hedge's, tuned to a horizon and a loss range; AdaHedge's own guarantee is a
different and larger expression, so the bound is shown as context rather than as
AdaHedge's own.

**AdaHedge is the headline learner** because it has no tuning knob. Hedge needs a
learning rate that depends on the horizon and on the range of the losses, neither
of which is known in advance, and the range of a portfolio return stream changes
with the volatility regime. AdaHedge (de Rooij, van Erven, Grunwald and Koolen
2014) sets its own rate from the accumulated mixability gap and is scale free, a
property verified in `test_learners.py::test_adahedge_is_scale_free`: multiplying
every loss by 137 leaves its allocations unchanged.

![AdaHedge allocations](results/figures/allocations_adahedge.png)

AdaHedge held an average effective breadth of **2.0** signals out of 15. Equal
weight, by construction, held 15, and `fixedshare` held 14.9.

---

## Method

**Universe.** Value-weighted daily returns on 48 industry portfolios from the
Kenneth R. French Data Library, 1963-07 to 2026-04: **15,833 trading days, 48
assets**, no filtering. An earlier version dropped one industry for incomplete
coverage measured over the whole sample; that is a look-ahead hazard and was
removed. The rank construction leaves a missing asset out of that date's
cross-section, so no imputation is needed.

Industry portfolios rather than individual stocks is a deliberate trade. It costs
cross-sectional breadth, and it tests most of these anomalies outside the setting
they were documented in. It buys three things that matter more for a study about
methodology: the universe is free of survivorship bias by construction, because a
portfolio never delists; there is no index-membership series to align, so a whole
class of look-ahead bias cannot occur; and the dataset is a public file anyone can
re-download. The free alternative, building a universe from currently-listed
tickers on a retail price API, is survivorship-biased by construction and could
not support any of the claims made here.

**Portfolio construction.** Every signal maps to the same shape. At each
rebalance the cross-section is converted to ranks, demeaned, and rescaled to unit
gross exposure, giving a dollar-neutral book with `sum |w| = 1`. Ranks rather
than z-scores, so a portfolio is invariant to any monotone rescaling of the
signal. Between rebalances the weights drift with realised returns and gross
exposure is allowed to float; resetting it daily would be a real trade, and an
earlier version performed that trade for free, which understated turnover by more
than half.

**Rebalance frequency.** Monthly, because every signal in the library is
published at monthly frequency. This is a choice made from the literature rather
than from the data, which is stronger than choosing whichever frequency scored
best. Weekly and quarterly appear under robustness.

**Costs and netting.** Ten basis points one way on traded notional, charged on
the **combined** book rather than on the sum of the component books. When
signals disagree about an asset their orders net before reaching the market,
which is what systematic managers do in production and one reason a blend can
survive costs that would kill its components
(`test_portfolio_and_stats.py::test_netting_reduces_traded_notional`).

**Sample protocol.** The split date was fixed before any result was inspected.
Development 1968-07 to 1999-12 (378 rounds), holdout 2000-01 to 2026-04 (316
rounds). Rebalance frequency, cost assumption, the Hedge learning rate, the Fixed
Share switching parameter and the trailing-window length of the fitted baselines
are all set on development data only. One qualification, recorded in `AUDIT.md`:
the learning rate is calibrated on the whole development sample and the learner
is then replayed from round zero, so a development-sample allocation depends on
later development data. The holdout is unaffected.

**Combination rules.** Online learners: `hedge`, `adahedge`, `fixedshare`
(Herbster and Warmuth 1998), `ogd` (Zinkevich 2003), and `ftl`, which is included
precisely because it has linear worst-case regret and is what a researcher does
informally when picking last year's best signal. Fitted baselines: `roll_mean`,
`roll_sharpe`, `roll_topk`, `roll_mv`, all on a 36-month trailing window, with
`roll_mv` shrinking its covariance halfway toward the diagonal in the spirit of
Ledoit and Wolf (2004). Static benchmarks: `uniform`, `mom_family`,
`mom_12_1_only`. Hindsight oracles: `oracle_fixed`, and `oracle_shift`, the best
sequence of signals allowed at most twenty switches, computed by dynamic
programming over the `(round, signal, switches used)` trellis in `O(T N k)`.

---

## The hypothesis this study was built on, and why it failed

Fixed Share was the point. Alpha decay and factor rotation mean the identity of
the best signal changes, so regret against the best *fixed* signal is arguably the
wrong target, and Fixed Share bounds regret against the best *sequence* instead.
It finished with a holdout Sharpe of 0.08 and an effective breadth of 14.9
signals out of 15, which is equal weight with extra steps.

The horizon-tuned learning rate is far too conservative for this data. A sweep
over the learning rate and the switching parameter, written to
`results/tables/fixedshare_sweep.csv`, shows mean effective breadth falling from
14.9 signals at the theory-tuned rate to 7.1 at three times that rate and 2.7 at
a hundred times. Tripling the rate with a small switching parameter gives a
development Sharpe of 0.66 and a holdout Sharpe of 0.29, the best cell of the
grid on both. That is not evidence that the algorithm cannot be tuned; it is
evidence that the rate the theory prescribes is not the rate that works, which is
the case for parameter-free methods such as AdaHedge that remove the choice
entirely.

More importantly, **the rotation premise itself is not supported.** The
`oracle_shift` comparator reaches a holdout Sharpe of 1.46, three times
`oracle_fixed`, which looks like enormous unexploited value in switching between
signals. It is not. Allowing `k` switches with hindsight improves the objective
whether or not any real rotation exists, because hindsight over a larger decision
set always helps. Shuffling the rounds destroys every temporal structure while
leaving the cross-sectional distribution intact, so re-running the same dynamic
programme on shuffled data isolates the hindsight component.

![Rotation placebo](results/figures/rotation_placebo.png)

| switches allowed | real gain | shuffled mean | shuffled 95th pct | hindsight share |
|---:|---:|---:|---:|---:|
| 5 | 1.079 | 1.085 | 1.306 | **101%** |
| 10 | 1.743 | 1.773 | 2.036 | **102%** |
| 20 | 2.791 | 2.761 | 3.035 | 99% |
| 30 | 3.592 | 3.521 | 3.799 | 98% |
| 40 | 4.315 | 4.154 | 4.405 | 96% |

**The real curve does not exceed the shuffled 95th percentile at any switch
budget, and at the two smallest budgets it sits below the shuffled mean.** There
is no detectable rotation effect at all: the entire apparent advantage of the
switching oracle is the hindsight used to construct it. `oracle_shift` should be
read as an upper bound on wishful thinking, not as an attainable target, and a
switching oracle reported without this control is an artefact.

Reaching that conclusion cost the study its original hypothesis. It is here
because deleting it would have left a stronger-looking and less true result.

---

## Robustness

Holdout Sharpe by configuration. Every discretionary choice is held fixed; only
the stated dimension changes.

| variant | rounds | best online | `mom_family` | best fitted | `uniform` | PBO |
|---|---:|---:|---:|---:|---:|---:|
| monthly (primary) | 694 | 0.32 | 0.26 | 0.13 | 0.09 | 0.13 |
| weekly | 3020 | 0.14 | 0.07 | −0.23 | −0.09 | 0.06 |
| quarterly | 231 | 0.30 | **0.33** | 0.19 | 0.19 | 0.33 |
| monthly, learners fed net returns | 694 | 0.29 | 0.26 | 0.13 | 0.09 | 0.23 |

Group means tell the same story more reliably than any single rule: fitted
baselines are the worst group in all four configurations, and at weekly
rebalancing all four fitted rules are negative out of sample.

The strength of the central comparison varies a lot with sampling frequency, and
that is worth stating plainly rather than averaging away:

| variant | `hedge` − `roll_mean` | `mom_family` − `roll_mean` | `adahedge` − `mom_family` |
|---|---:|---:|---:|
| weekly | **t = 4.13** | **t = 3.05** | t = 0.58 |
| monthly | **t = 2.20** | **t = 2.09** | t = 0.55 |
| monthly, net losses | t = 1.86 | t = 1.73 | t = 0.29 |
| quarterly | t = 1.09 | t = 1.87 | t = −0.28 |

The fitted rules lose decisively at 3020 weekly rounds, marginally at 694 monthly
rounds, and not at all at 231 quarterly rounds. That is what a real but modest
effect looks like as sample size falls, and it is also a warning: the monthly
result is one 2-sigma finding, uncorrected for the eight pairwise comparisons in
the table above. The claim that does not move is the last column. Across all four
configurations the online learners are indistinguishable from the static momentum
blend, with t statistics between −0.28 and +0.58.

---

## Reproducing

```bash
git clone https://github.com/yash-kumar16/no-regret-alpha
cd no-regret-alpha
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/run_study.py            # primary configuration, a few minutes
make robustness                        # the three variants in the table above
pytest -q                              # 46 tests, about 8 seconds
```

The first command that touches data downloads roughly 12 MB from the French
library into `data/raw/`, which is git-ignored. Every later run reads the cache.
The `results/` directory is committed, so the tables and figures in this README
are visible without running anything.

Results shift slightly as the French library extends: the numbers here were
produced with data through 2026-04. Every number in this README is written by
`scripts/run_study.py` into `results/`, so re-running updates the tables and
figures together. The only randomness in the pipeline is the placebo shuffle and
the bootstrap, both seeded.

---

## Tests

The test suite is the part worth reading first. A backtest with look-ahead bias
produces a beautiful equity curve and no error, so the only defence is a test
that fails when the leak exists.

**`tests/test_no_lookahead.py`**

* Every one of the fifteen signals is recomputed on a panel whose entire future
  has been overwritten with noise, and every past signal value must be
  bit-identical.
* Positive controls on the harness itself: a planted signal equal to next month's
  realised return must score above 5, a one-week version must beat the honest
  benchmark by more than 1.0, and the month-ahead version must beat the
  week-ahead one. If the backtester failed to reward foresight it would not be
  measuring anything, and no other result in the repository would mean anything.
* An end-to-end causality test: one holding period's returns are replaced with
  noise and the whole chain is re-run, from signal construction through books and
  learner to allocations. Every allocation at or before that period must be
  bit-identical, and every allocation after it must change.
* All nine adaptive rules, not two, are checked round by round: perturbing round
  100's losses must leave allocations up to round 100 unchanged and must change
  every allocation afterwards. The second half of that assertion is what catches
  a rule that has silently stopped learning.
* A book formed at a rebalance date earns nothing on that date, and its first
  return equals the hand-computed weighted return of the following day.
* Delaying a working signal by three months must not improve it.

**`tests/test_learners.py`**

* The Hedge regret bound, on random losses and against a constructed adversary,
  with follow-the-leader as a negative control.
* The `k`-switch dynamic programme against exhaustive enumeration over all `3^8`
  paths, plus monotonicity in the switch budget, respect for the budget, and
  reduction to the best fixed signal at `k = 0`.
* Simplex projection against 200 random brute-force comparisons.
* AdaHedge scale invariance and sublinear regret growth.

**`tests/test_portfolio_and_stats.py`**

* Dollar neutrality, unit gross exposure, monotone-transform invariance, refusal
  to trade a cross-section below the minimum breadth, linear cost scaling,
  turnover of a full position flip equal to one, and the netting property.
* Newey-West coefficients match OLS, and its zero-lag standard errors are shown
  to be White's rather than OLS under heteroskedasticity, which is a distinction
  the first version of this write-up got wrong.
* PBO is near one half on pure noise and below 0.2 when one strategy has a
  genuine persistent edge. The deflated Sharpe falls as trials rise, and the
  expected maximum Sharpe grows like `sqrt(2 ln N)`.

---

## Layout

```
nra/
  data.py        French library loaders, mirror fallback, caching, rebalance calendar
  signals.py     the fifteen signals, each with its published reference
  portfolio.py   ranks to weights, the backtester, cost accounting, netting
  learners.py    Hedge, AdaHedge, Fixed Share, OGD, FTL, simplex projection,
                 and the k-switch dynamic programme
  baselines.py   the fitted rules, written to the same causal interface
  regret.py      regret against four comparators, the bound, the rotation placebo
  stats.py       Sharpe inference, deflated Sharpe, PBO by CSCV, Newey-West,
                 stationary block bootstrap for differences between rules
  study.py       the experiment, the sample protocol, cost curves, evaluation
  plots.py       figures
scripts/run_study.py    one command, every table and figure
tests/                  46 tests
results/                CSV tables, PNG figures, and a run manifest
AUDIT.md                what an adversarial review found, and what was fixed
```

---

## Deliberate omissions

* **No machine learning on the signals themselves.** The combination layer is
  where the interesting statistical question lives; a gradient-boosted model on
  fifteen features would have buried it under its own hyperparameters.
* **No capacity or market-impact model.** Industry portfolios have no meaningful
  volume series attached, so an Amihud or Kyle-lambda capacity estimate would
  have been invented rather than measured. The cost curve answers the honest
  version of the question instead.
* **No intraday data.** Every signal is daily or slower and the fill assumption
  is close to close, so nothing depends on modelling the order book.
* **No parameter search over signal definitions.** Every lookback is the standard
  one from the source paper. Tuning them would have multiplied the trial count
  and pushed the deflated Sharpe ratio down further, which is the correct
  disincentive.

---

## References

Bailey, D. and Lopez de Prado, M. (2014). The Deflated Sharpe Ratio. *Journal of
Portfolio Management* 40(5), 94-107.

Bailey, D., Borwein, J., Lopez de Prado, M. and Zhu, Q. (2014). Pseudo-Mathematics
and Financial Charlatanism. *Notices of the AMS* 61(5), 458-471.

Cesa-Bianchi, N. and Lugosi, G. (2006). *Prediction, Learning, and Games*.
Cambridge University Press.

de Rooij, S., van Erven, T., Grunwald, P. and Koolen, W. (2014). Follow the
Leader If You Can, Hedge If You Must. *JMLR* 15, 1281-1316.

Duchi, J., Shalev-Shwartz, S., Singer, Y. and Chandra, T. (2008). Efficient
Projections onto the L1-Ball for Learning in High Dimensions. *ICML*.

Freund, Y. and Schapire, R. (1997). A Decision-Theoretic Generalization of
On-Line Learning. *JCSS* 55(1), 119-139.

Harvey, C., Liu, Y. and Zhu, H. (2016). ... and the Cross-Section of Expected
Returns. *Review of Financial Studies* 29(1), 5-68.

Herbster, M. and Warmuth, M. (1998). Tracking the Best Expert. *Machine
Learning* 32, 151-178.

Ledoit, O. and Wolf, M. (2004). A Well-Conditioned Estimator for Large-Dimensional
Covariance Matrices. *Journal of Multivariate Analysis* 88(2), 365-411.

Moskowitz, T. and Grinblatt, M. (1999). Do Industries Explain Momentum?
*Journal of Finance* 54(4), 1249-1290.

Newey, W. and West, K. (1987). A Simple, Positive Semi-Definite,
Heteroskedasticity and Autocorrelation Consistent Covariance Matrix.
*Econometrica* 55(3), 703-708.

Politis, D. and Romano, J. (1994). The Stationary Bootstrap. *JASA* 89(428),
1303-1313.

Zinkevich, M. (2003). Online Convex Programming and Generalized Infinitesimal
Gradient Ascent. *ICML*.

Data: Kenneth R. French Data Library,
<https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html>.

---

MIT licensed. Built by Yash Kumar, MSc Mathematics and Computation, LSE.