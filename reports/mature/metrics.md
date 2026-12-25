# Training report

Generated 2026-12-25T19:03:41.512445+00:00 (v1.1.0)

## Data splits (out-of-time)

| split | n | bad rate | from | to |
|---|---|---|---|---|
| train | 40,483 | 15.67% | 2007-06-01 | 2011-12-01 |
| valid | 49,591 | 16.36% | 2012-01-01 | 2012-12-01 |
| test | 71,414 | 21.03% | 2013-01-01 | 2013-12-01 |

## Test metrics

| model | AUC | Gini | KS | PR-AUC | Brier |
|---|---|---|---|---|---|
| logistic_regression | 0.6727 | 0.3454 | 0.2521 | 0.3374 | 0.1579 |
| catboost | 0.6870 | 0.3741 | 0.2726 | 0.3517 | 0.1560 |

## Decision threshold (max_profit, chosen on validation)

Reject if P(bad) >= 0.37: precision 0.421, recall 0.196, F1 0.267, approval rate 90.2%

## Realised P&L on test loans (total_pymnt - funded_amnt)

- Approve all: 15,304,257 USD
- With model: 26,323,315 USD (64,424 of 71,414 loans approved)
- Uplift: 11,019,059 USD (154.30 USD per applicant)

Ignores funding cost, servicing fees and time value of money.

## Missing values (share of rows)

| feature | train | valid | test |
|---|---|---|---|
| mths_since_last_delinq | 63.1% | 59.0% | 56.6% |
| emp_length_years | 2.6% | 3.7% | 3.8% |
| collections_12_mths_ex_med | 0.4% | 0.0% | 0.0% |
| revol_util | 0.2% | 0.1% | 0.1% |

First issue quarter in which each late-reported bureau field is present for most loans: `tot_coll_amt` 2012Q4, `tot_cur_bal` 2012Q4, `total_rev_hi_lim` 2012Q4.

Features: 29 used; excluded stages [], excluded features [], dropped because never observed in training ['tot_coll_amt', 'tot_cur_bal', 'total_rev_hi_lim', 'total_balance_to_income', 'revol_bal_to_limit'].
