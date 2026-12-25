# Training report

Generated 2026-12-25T19:05:26.841244+00:00 (v1.1.0)

## Data splits (out-of-time)

| split | n | bad rate | from | to |
|---|---|---|---|---|
| train | 90,074 | 16.05% | 2007-06-01 | 2012-12-01 |
| valid | 71,414 | 21.03% | 2013-01-01 | 2013-12-01 |
| test | 69,307 | 21.06% | 2014-01-01 | 2014-12-01 |

## Test metrics

| model | AUC | Gini | KS | PR-AUC | Brier |
|---|---|---|---|---|---|
| logistic_regression | 0.6733 | 0.3467 | 0.2535 | 0.3438 | 0.1570 |
| catboost | 0.6801 | 0.3603 | 0.2644 | 0.3486 | 0.1566 |

## Decision threshold (max_profit, chosen on validation)

Reject if P(bad) >= 0.22: precision 0.344, recall 0.456, F1 0.392, approval rate 72.1%

## Realised P&L on test loans (total_pymnt - funded_amnt)

- Approve all: -65,475,922 USD
- With model: -14,544,156 USD (49,984 of 69,307 loans approved)
- Uplift: 50,931,766 USD (734.87 USD per applicant)

Ignores funding cost, servicing fees and time value of money.

## Missing values (share of rows)

| feature | train | valid | test |
|---|---|---|---|
| revol_bal_to_limit | 73.8% | 0.0% | 0.1% |
| total_balance_to_income | 73.8% | 0.0% | 0.0% |
| tot_cur_bal | 73.8% | 0.0% | 0.0% |
| total_rev_hi_lim | 73.8% | 0.0% | 0.0% |
| tot_coll_amt | 73.8% | 0.0% | 0.0% |
| mths_since_last_delinq | 60.8% | 56.6% | 49.7% |
| emp_length_years | 3.2% | 3.8% | 4.5% |
| collections_12_mths_ex_med | 0.2% | 0.0% | 0.0% |
| revol_util | 0.1% | 0.1% | 0.1% |

First issue quarter in which each late-reported bureau field is present for most loans: `tot_coll_amt` 2012Q4, `tot_cur_bal` 2012Q4, `total_rev_hi_lim` 2012Q4.

Features: 27 used; excluded stages ['lc_pricing', 'lc_listing'], excluded features [], dropped because never observed in training [].
