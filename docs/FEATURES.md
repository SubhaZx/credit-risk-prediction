# Feature availability: when is each feature known?

A feature may only be used if it exists **at the moment the decision is made**. For a
Lending Club loan, information arrives in this order, all of it before the loan is funded:

| Stage | What happens | Examples |
|---|---|---|
| `application` | Borrower fills in the form | loan amount, term, income, employment length, purpose |
| `bureau` | Lending Club pulls the credit report | delinquencies, inquiries, open accounts, revolving balance, `tot_cur_bal` |
| `underwriting` | Lending Club computes and checks | DTI, income verification |
| `lc_pricing` | Lending Club's own risk model prices the loan | `grade`, `sub_grade`, `int_rate`, and `installment` (computed from the rate) |
| `lc_listing` | Loan is listed to investors | `initial_list_status` (whole or fractional) |
| *after funding* | Repayment happens | payments, recoveries, late fees, `last_*` dates: **never used** (leakage) |

## Two decision points, two feature sets

* **Investor view (default model).** An investor decides whether to fund a loan that Lending
  Club has already listed. Grade, sub-grade and interest rate are on the listing, so using
  them is legitimate. The model then *refines* Lending Club's risk assessment.
* **Lender view.** A lender scoring a raw application has not priced it yet, so grade,
  sub-grade, interest rate and installment do not exist: they are the *output* of a risk
  model. Using them there would be circular. Train this view with

  ```yaml
  features:
    exclude_stages: [lc_pricing, lc_listing]
  ```

  The Colab notebook trains both and reports the difference in the README.

## The four features that need care

* **`grade`, `sub_grade`.** Assigned by Lending Club's credit model after the bureau pull and
  before listing. Known to an investor; not known to a lender scoring a fresh application.
  They are encoded as fixed ordinals (A=0 ... G=6, A1=0 ... G5=34).
* **`int_rate`.** Set from the sub-grade (plus market adjustments). Same stage as the grade, so
  the same rule applies. `installment`, `term_x_int_rate` and `installment_to_monthly_income`
  are computed from it and inherit its stage.
* **`tot_cur_bal`** (total current balance of all accounts), together with `tot_coll_amt` and
  `total_rev_hi_lim`. Credit-bureau totals from the report pulled at application, so they are
  available at decision time. **But they exist only for newer loans**, see the next section.

## Old vs new loans: bureau data availability

Three bureau totals, and the two ratios built on them, are present only for loans issued from
late 2012 onwards:

| Issue year | Resolved loans | `tot_coll_amt` / `tot_cur_bal` / `total_rev_hi_lim` missing |
|---|---|---|
| 2007-2011 | 40,483 | 100% |
| 2012 | 49,591 | 52.4% |
| 2013 | 71,414 | 0% |
| 2014 | 69,307 | 0% |

The first issue quarter in which most loans have them is **2012Q4** (computed on every run:
`reports/missing_values_by_quarter.csv`).

**What this is.** A change in what Lending Club recorded, not a change in borrowers. Older
loans in this extract simply have no value for these fields; it does not mean those borrowers
had zero balances or zero collections. The file does not say why the fields start in 2012; the
pattern (all missing, then half, then none) is what a data-collection change looks like.

**Why it matters for the model.**

* **Train and test differ.** With train = 2007-2012 and test = 2014, the fields are missing
  for 73.8% of training loans and 0% of test loans. The model learns mostly from loans without
  these fields and is scored only on loans with them.
* **Missing is confounded with loan age.** "Missing" marks a loan issued before late 2012:
  a different economy, different Lending Club underwriting, different interest rates. A model
  can learn "missing → old-loan risk pattern", a signal that never appears at scoring time.
* **Learned from a small slice.** The relationship between these fields and default is
  learned from the 26.2% of training loans (late 2012) that have them.
* **Earlier train periods cannot use them at all.** In the mature-split experiment (train ≤
  2011) they are 100% missing, so the pipeline drops them and records that in the report
  (`dropped_never_observed`).

**How the code handles it.** CatBoost handles NaN natively; the logistic baseline imputes the
median and adds a missing-value indicator. The training report lists missing shares for train,
valid and test. The notebook trains a model **without** these fields. Result on real data: CatBoost test AUC
0.694 without them vs 0.696 with them (**-0.002**). They add almost nothing, so dropping them
is the simpler and safer choice: no feature whose meaning changes with loan age.

Caveat: the public file does not say *when* each bureau field was captured. The Lending Club
data dictionary describes them as values at application; the fields refreshed later
(`last_credit_pull_d`, `last_pymnt_d`, ...) are on the leakage list and excluded.

## Every feature

The table below is generated from `FEATURE_SOURCE` in `src/credit_risk/features.py`
(`python -c "from credit_risk.features import feature_table_markdown as f; print(f())"`).
A unit test fails if a feature is added to the code without being listed here.

| Feature | Stage | Source |
|---|---|---|
| `loan_amnt` | application | amount requested by the borrower |
| `annual_inc` | application | self-reported annual income |
| `term_months` | application | 36 or 60 months, chosen by the borrower |
| `emp_length_years` | application | from emp_length ('10+ years' -> 10) |
| `loan_to_income` | application | loan_amnt / annual_inc |
| `home_ownership` | application | RENT / OWN / MORTGAGE / OTHER |
| `purpose` | application | loan purpose chosen by the borrower |
| `delinq_2yrs` | bureau | 30+ day delinquencies in the last 2 years |
| `inq_last_6mths` | bureau | credit inquiries in the last 6 months |
| `mths_since_last_delinq` | bureau | months since last delinquency (missing = never) |
| `open_acc` | bureau | open credit lines |
| `pub_rec` | bureau | derogatory public records |
| `revol_bal` | bureau | revolving balance |
| `revol_util` | bureau | revolving utilisation, % |
| `total_acc` | bureau | total credit lines ever |
| `acc_now_delinq` | bureau | accounts currently delinquent |
| `collections_12_mths_ex_med` | bureau | collections in last 12 months, excl. medical |
| `tot_coll_amt` | bureau | total collection amounts ever owed; not reported for older loans |
| `tot_cur_bal` | bureau | total current balance of all accounts; not reported for older loans |
| `total_rev_hi_lim` | bureau | total revolving credit limit; not reported for older loans |
| `credit_history_years` | bureau | issue date - earliest_cr_line |
| `total_balance_to_income` | bureau | tot_cur_bal / annual_inc |
| `revol_bal_to_limit` | bureau | revol_bal / total_rev_hi_lim |
| `delinquency_rate` | bureau | delinq_2yrs / total_acc |
| `accounts_per_credit_year` | bureau | total_acc / credit_history_years |
| `dti` | underwriting | monthly debt payments / monthly income, computed by Lending Club |
| `verification_status` | underwriting | whether Lending Club verified the income |
| `int_rate` | lc_pricing | interest rate set by Lending Club from its risk grade |
| `installment` | lc_pricing | monthly payment, computed from amount, term and int_rate |
| `grade_num` | lc_pricing | Lending Club risk grade A-G as 0-6 |
| `sub_grade_num` | lc_pricing | Lending Club sub-grade A1-G5 as 0-34 |
| `installment_to_monthly_income` | lc_pricing | installment / (annual_inc / 12) |
| `term_x_int_rate` | lc_pricing | term_months * int_rate |
| `initial_list_status` | lc_listing | w = whole loan, f = fractional listing |
