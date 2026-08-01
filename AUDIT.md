# Audit log

Before publishing, this repository was handed to an independent reviewer with a
single instruction: assume the result is wrong and find out why. The reviewer had
the code, the tests, the result files and a Python session, and was told not to be
encouraging.

Twenty-one findings came back. Four changed a headline number, and one of them
overturned the study's original conclusion. Thirteen are written up individually
below, one was rejected on evidence, and the remaining seven were cosmetic and
are grouped near the end. This file records all of them, because the fixes are
more informative than the finished result, and because anyone reading the
repository is entitled to know what was wrong with it a version ago.

A second pass, fact-checking the write-up rather than the code, then found twenty
numerical or overstated claims in the prose. Those are corrected in place in the
README. The pipeline itself was verified deterministic and reproduced its own
tables byte for byte.

Figures quoted in this file are from the run that was audited. The French library
extends over time, so a current run produces slightly different values; the
README always reflects the latest run and `results/tables/` is the source of
truth for any specific number.

---

## Findings that changed a result

### 1. The original headline was measuring concentration, not learning

*Reported as fatal. Confirmed. Conclusion rewritten.*

The first version claimed that online learners degrade less out of sample than
fitted combination rules, and attributed that to the absence of fitting. The
reviewer observed that the learners which concentrated at all put nearly all of
their holdout weight on three momentum signals (1.00 for `adahedge`, 0.93 for
`hedge` and 0.61 for `ogd`, against 0.22 for the one learner that failed), and
asked the obvious question: what does an equal
weight over the momentum family do, given that the family is defined by the
published taxonomy and therefore uses no information from the data at all?

It does almost the same thing. `mom_family` was added as a mandatory benchmark
in `study.add_reference_books`, and the difference between it and the best online
learner is 0.06 of Sharpe on the holdout, with a bootstrap t of 0.55. The
learners do not beat it.

What survives is narrower and is now stated that way: both the learners and the
static momentum blend beat the fitted rules, with bootstrap t statistics near
2.1 to 2.3, and the operative distinction is concentration rather than fitting.
The learners' contribution is that they reach that concentration causally,
without the researcher naming the family in advance.

### 2. Drifting weights were rescaled to unit gross every day, and the trade was free

*Reported as fatal. Confirmed. Accounting bug.*

`portfolio.backtest_weights` recomputed `positions = grown / abs(grown).sum()`
on every date. Resetting gross exposure daily is a real trade, it was never added
to turnover, and it was never charged. The reviewer measured 1.68 times gross
book per year of uncharged trading against 2.41 reported.

Fixed by letting gross exposure float between rebalances, which is what an
unmanaged book actually does, and by reporting the realised exposure as a new
field on `BacktestResult`. Break-even costs fell by roughly a third across the
board.

### 3. The universe filter used full-sample information

*Reported as serious. Confirmed and removed.*

`load_universe` defaulted to dropping any asset without complete coverage over
the whole requested window, holdout included. In this dataset the effect was
benign, because the one asset dropped is missing only at the very start of the
sample, but the rule as written would delete an asset from its entire history
because of something that happened in 2010. The reviewer also showed the choice
moved the headline: keeping all 48 assets changes the decay ratio from 0.49 to
0.67.

The default is now zero filtering. The rank construction already handles a
missing asset by leaving it out of that date's cross-section, so the filter was
buying a balanced panel and nothing else.

### 4. One degenerate signal was deleting rounds for all fifteen

*Reported as serious. Confirmed.*

`tsmom` is the sign of a trailing twelve-month return. When every industry has
trended the same way the cross-section is constant, the book is flat, and the
old availability test, which asked whether the book was all zeros, marked the
round unavailable. Since `loss_matrix` drops any round with a missing signal,
51 of 680 rounds vanished for every rule at the time of the audit, and the
missing rounds were selected by one signal's degeneracy in exactly the
strong-trend periods that matter most.

Availability is now taken from whether the signal itself exists, not from whether
its book happens to be flat. A flat book earns zero, which is a real return, and
the round count went from 629 to 680.

---

## Findings that changed the write-up but not the result

### 5. Factor data covers 78% of the holdout, and nothing said so

The mirrored daily Fama-French file ends 2019-07-31, so every alpha and t
statistic attributed to the 2000 to 2025 holdout was in fact measured on 2000 to
2019. The guard `if len(aligned) > 250` hid it. `evaluate` now records
`ff_coverage`, `ff_start` and `ff_end` on every row, logs a warning below 95%
coverage, and the README states the factor window explicitly.

### 6. A claim the code contradicted

The README stated that AdaHedge's regret was negative between 1992 and 2010,
"meaning the adaptive mixture beat every fixed signal outright." Regret is
measured against the signal that is best over the *whole* sample, so negative
regret means it beat that one signal, not all of them. A separate
`regret_vs_running_best` series against the running minimum over signals is now
computed, and it shows that no implementable rule ever beat every fixed signal at
any point. The claim was removed.

### 7. The Hedge bound was quoted for AdaHedge, and printed for rules it does not cover

`regret.diagnose` gave every rule, including equal weight and the hindsight
oracles, the same `R sqrt(T ln N / 2)` bound. That expression is Hedge's, tuned
to a horizon, and it is not AdaHedge's guarantee. The bound is now reported only
where it applies and is described as Hedge's.

### 8. `roll_mv` was silently dead at quarterly frequency

A covariance matrix cannot be estimated from a window of 12 observations across
15 signals, so the rule fell back to equal weight on every round and the
quarterly robustness table reported the wrong number for the best fitted
baseline. The fallback now increments a counter and the constructor logs a
warning.

### 9. Statistical significance was implied rather than measured

The comparative claim rests on a difference between two Sharpe ratios over 302
holdout months, and the original write-up gave no standard error for it.
`stats.sharpe_difference_test` now bootstraps the difference with a stationary
block bootstrap, resampling both series on the same block indices so their
contemporaneous correlation is preserved. Every claim in the README that rests
on a difference now carries a t statistic, including the ones that fail.

### 10. Trials were undercounted for the deflation

`n_trials` counted 15 signals plus 10 rules and ignored the three robustness
configurations the repository also reports. It is now 69, which raises the
expected maximum Sharpe under the null by roughly a tenth and pushes every
deflated Sharpe ratio further down. The variance of trial Sharpes is now computed
over the actual trial set rather than the signals alone.

### 11. Newey-West at zero lags is White, not OLS, and had no small-sample correction

The test named `test_newey_west_reduces_to_ols_at_zero_lags` compared only
coefficients, which coincide for any sandwich estimator, so it could never have
failed. It has been renamed and a real standard-error assertion added against a
heteroskedastic process. An `n / (n - k)` correction was added, which lowers
every reported t statistic slightly.

### 12. The causality test covered two of the nine adaptive rules

`test_every_rule_allocates_before_it_sees_the_round` is now parameterised over
all five online learners and all four fitted baselines, and a new
`test_end_to_end_pipeline_is_causal` perturbs one holding period's returns and
checks the whole chain, from signal construction through to the learner's
allocations. The end-to-end test passes, which is the first direct evidence that
the pipeline as a whole is causal rather than each piece separately.

### 13. Numbers in the prose that the result files did not support

Corrected: a dev Sharpe rounded the wrong way; "eight of fifteen signals lose
money" quoted without saying on what basis, when the file gives seven negative
gross and eight negative net; "eighth and tenth out of ten" when the ranks were
sixth and ninth; "the ordering reverses almost completely" when the rank
correlation is close to zero rather than close to minus one; a break-even table
that omitted `fixedshare`, the one online learner whose break-even was low, which
is exactly the entry that complicates the story; a turnover comparison that held
on the holdout but not on the development sample; and `inf` reported for a
break-even, because the cost grid stopped at 50 basis points. The grid now runs
to 80, which resolves every implementable rule and leaves `inf` only for the
untradable switching oracle.

---

## One finding that was reported and turned out to be wrong

The reviewer argued that rescaling the combined book to unit gross gives
diversified rules an undisclosed leverage of up to 2.8 times, and that this,
rather than turnover discipline, drives the cost-tolerance result.

The first half is correct and is now reported: `portfolio.netting_ratio` returns
the pre-rescaling gross exposure, and the mean leverage multiplier appears in the
headline table. The second half does not hold. Both the return and the cost of a
book scale linearly with its size, so a constant leverage multiplier leaves the
Sharpe ratio and the break-even cost unchanged. Re-running the cost curve with
`renormalise=False`, which removes the multiplier entirely, moves AdaHedge's
Sharpe at 50 basis points from 0.008 to 0.003 and equal weight's from −0.410 to
−0.364. The ordering and the size of the gap are unaffected.

This is recorded because a reviewer being wrong about one thing does not make
them wrong about the other twenty, and because the check was worth running.

---

## Cleared

The reviewer verified and cleared: the alignment of holding-period returns to
learner rounds, with no off-by-one; the sequencing of trade, cost, return and
drift inside the backtester; that no hyperparameter touches the holdout; the
AdaHedge implementation against de Rooij et al., including that `predict` and the
allocation reconstructed inside `update` are bit-identical; the `k`-switch
dynamic programme against exhaustive enumeration on 400 random problems; the
simplex projection; the Sharpe standard error against simulation; the expected
maximum Sharpe against simulation to within 1.5%; the deflated Sharpe formula;
the PBO rank and logit conventions; the Bartlett kernel and the lag rule; and
every signal construction.

The reviewer also singled out the rotation placebo as the strongest piece of work
in the repository, which is worth recording only because that test is what
destroyed the study's original hypothesis.

One claim about the placebo did not survive a later self-check and was corrected
without prompting: the write-up said the real rotation curve sits inside the
shuffled band at every switch budget, when on the audited run it crossed the 95th
percentile at three of the nine budgets tested. The README now reports the
hindsight share as a range read straight from
`results/tables/rotation_placebo.csv` rather than asserting a single verdict.

---

## The seven cosmetic findings

Grouped rather than itemised because none of them changed a number. Dead code:
`regret.diagnose` computed a running-best comparator and discarded it behind a
lint suppression, which is now the `regret_vs_running_best` series. Unused public
API: `stats.probabilistic_sharpe_ratio`, `learners.best_fixed_mixture`,
`RegressionResult.to_row`, `BacktestResult.summary` and `signals.signal_table`
were defined and exported but never called, which is how the README's
hand-maintained signal table was allowed to drift out of step with the code.
`Dataset.skiprows` was declared, set on four datasets, and never read. Two
datasets in the registry were downloaded and never used. And `study.run_all`
recomputed a loss range that `build_learners` had already derived from the same
expression.

---

## Remaining known limitations

* The learning rate for `hedge`, `ogd` and `fixedshare` is calibrated on the
  entire development sample and the learner is then replayed from round zero, so
  a development-sample allocation at round 5 depends on development data through
  1999. The holdout is unaffected, and recalibrating on the first half of the
  development sample alone moves the holdout Sharpe of `hedge` by under 0.01, and
  in the direction that works against the reported result. The dependence is
  real, small, and confined to the development window; it is noted rather than
  fixed.
* The Probability of Backtest Overfitting is 0.14 at monthly rebalancing, 0.06 at
  weekly, 0.22 with net-return losses and 0.30 at quarterly. All four are below
  0.5, but the spread is wide, and the quarterly figure rests on 226 rounds,
  which is thin for a procedure that enumerates every balanced split of ten
  blocks. The variation is reported rather than averaged away.
* The book formed at date `d` earns the return of `d + 1`, which requires holding
  at the close of `d`, the same close the signal is computed from. This is the
  standard convention for a daily signal and a next-day fill, but it is one bar
  more aggressive than a description of the form "trade on the day after the
  signal date" would imply.
