# Model card: Lending Club probability of default

**Task.** Estimate the probability that a personal loan ends as *Charged Off / Default*
(bad = 1) rather than *Fully Paid* (good = 0), using only information available when the
application is decided.

**Intended use.** Portfolio project / learning exercise. The default model (and API) is the
*investor view*: it needs Lending Club's grade, sub-grade and interest rate, so it applies to
loans Lending Club has already priced and listed, not to fresh applications. Raw applications
need the *lender-view* model (`configs/lender_view.yaml`, `docs/API.md`). Ranking applications and choosing an
approve/reject cut-off. Not validated for real lending decisions.

**Data.** Lending Club loans issued 2007-2014 (public Kaggle extract,
`loan_data_2007_2014.csv`, ~466k rows). Only resolved loans are used.

**Split (out-of-time).** Train: issued up to Dec 2012. Validation: 2013 (early stopping,
threshold). Test: 2014 (reported once).

**Features.** 34 features: 18 raw bureau/application numbers, 4 categoricals, 12 engineered
(term, employment length, credit history length, grade ordinals, income and balance ratios).
Each feature is tagged with the stage at which it becomes known (application, bureau,
underwriting, Lending Club pricing, listing): see `docs/FEATURES.md`. The default model is the
*investor view* (uses Lending Club's grade and rate); `features.exclude_stages:
[lc_pricing, lc_listing]` trains the *lender view* (27 features). Post-origination fields (payments, recoveries,
late fees, last credit pull date, ...) are excluded by an allow-list and a unit test.

**Models.** Logistic regression baseline (median impute, scaling, one-hot). CatBoost
champion with native categorical handling, early stopping on validation AUC.

**Metrics.** AUC, Gini, KS, PR-AUC, Brier (ranking + calibration); precision / recall / F1
and approval rate at the chosen threshold; realised P&L (`total_pymnt - funded_amnt`) of the
approved test loans vs approving everyone. Full numbers in `reports/metrics.md`.

**Results (test = 69,307 resolved 2014 loans, bad rate 21.1%).** CatBoost AUC 0.696,
Gini 0.391, KS 0.285, PR-AUC 0.364, Brier 0.154; logistic baseline AUC 0.690. Cut-off 0.23
(chosen on 2013): approval rate 71.9%, recall on bad loans 0.479, precision 0.360, realised
P&L uplift 51.4M USD vs approving everyone. Mature-split check (test 2013): CatBoost AUC 0.687.
AUC per issue quarter 0.684-0.712; score PSI train to test 0.049. Lender view (no Lending Club
grade / rate): CatBoost AUC 0.680. Without the late-reported bureau totals: AUC 0.694. Full
tables: README *Results* and `reports/`.

**Known limitations.**
* *Survivorship in recent vintages*: in a 2007-2014 snapshot, many 2014 loans (especially
  60-month) had not finished. Keeping only resolved loans over-represents early defaults
  in the test period, so the test bad rate is higher than the true long-run rate.
* *Reject inference*: we only see loans Lending Club approved. Applicants it rejected are
  missing, so the model has not learned about them.
* `int_rate`, `grade` and `sub_grade` are Lending Club's own risk pricing. The model builds
  on that assessment rather than replacing it.
* *Calibration*: predicted PDs are too low on the 2014 test year (observed bad rate is
  higher in every decile), a consequence of the immature vintage. Recalibrate before using
  PDs as absolute probabilities.
* *Feature availability*: `tot_coll_amt`, `tot_cur_bal`, `total_rev_hi_lim` (and ratios
  built on them) were not reported for older loans: missing for 73.8% of training loans and
  0% of test loans. The first issue quarter in which they are reported is in
  `reports/metrics.md`.
* P&L ignores funding cost, servicing fees, taxes and time value of money.
* No fairness analysis was done. Features such as `home_ownership` and income can correlate
  with protected attributes; a real deployment would need a fair-lending review.
