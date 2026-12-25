# Training report

Generated 2026-12-25T19:06:59.993500+00:00 (v1.1.0)

## Data splits (out-of-time)

| split | n | bad rate | from | to |
|---|---|---|---|---|
| train | 90,074 | 16.05% | 2007-06-01 | 2012-12-01 |
| valid | 71,414 | 21.03% | 2013-01-01 | 2013-12-01 |
| test | 69,307 | 21.06% | 2014-01-01 | 2014-12-01 |

## Test metrics

| model | AUC | Gini | KS | PR-AUC | Brier |
|---|---|---|---|---|---|
| logistic_regression | 0.6920 | 0.3840 | 0.2793 | 0.3609 | 0.1547 |
| catboost | 0.6940 | 0.3879 | 0.2808 | 0.3621 | 0.1542 |

## Decision threshold (max_profit, chosen on validation)

Reject if P(bad) >= 0.24: precision 0.356, recall 0.482, F1 0.410, approval rate 71.5%

## Realised P&L on test loans (total_pymnt - funded_amnt)

- Approve all: -65,475,922 USD
- With model: -14,540,573 USD (49,555 of 69,307 loans approved)
- Uplift: 50,935,349 USD (734.92 USD per applicant)

Ignores funding cost, servicing fees and time value of money.

## Missing values (share of rows)

| feature | train | valid | test |
|---|---|---|---|
| mths_since_last_delinq | 60.8% | 56.6% | 49.7% |
| emp_length_years | 3.2% | 3.8% | 4.5% |
| collections_12_mths_ex_med | 0.2% | 0.0% | 0.0% |
| revol_util | 0.1% | 0.1% | 0.1% |

First issue quarter in which each late-reported bureau field is present for most loans: `tot_coll_amt` 2012Q4, `tot_cur_bal` 2012Q4, `total_rev_hi_lim` 2012Q4.

Features: 29 used; excluded stages [], excluded features ['tot_coll_amt', 'tot_cur_bal', 'total_rev_hi_lim', 'total_balance_to_income', 'revol_bal_to_limit'], dropped because never observed in training [].
