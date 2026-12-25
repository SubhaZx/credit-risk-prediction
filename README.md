# Credit Risk Prediction (Lending Club 2007-2014)

[![CI](https://github.com/SubhaZx/credit-risk-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/SubhaZx/credit-risk-prediction/actions)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![CatBoost](https://img.shields.io/badge/model-CatBoost-purple)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SubhaZx/credit-risk-prediction/blob/main/notebooks/02_colab_run.ipynb)

Predicts the probability that a personal loan will default, using only information available
when the loan is decided. Validated out-of-time (train on older loans, test on the most recent
year) and served through a CLI and a REST API.

The project started as my own exploratory notebook. I audited it, found data leakage and
evaluation problems, and rebuilt it as a tested, reproducible pipeline. The audit is in
[`docs/REVIEW.md`](docs/REVIEW.md).

## Problem statement

A lender or an investor has to decide, for each loan application, whether to approve (fund) it.
Approving a loan that later defaults loses most of the principal; rejecting a good loan loses
the interest it would have earned.

**Goal:** estimate **P(default)** for each application from information known at decision time,
then choose an approve/reject cut-off that maximises realised profit.

* **Target:** `bad = 1` if the loan ended *Charged Off* or *Default*, `0` if *Fully Paid*.
  Loans still running (*Current*, *Late*, *In Grace Period*) have no outcome yet and are left
  out.
* **Constraint:** no information from after the decision (payments, recoveries, late fees,
  last credit pull). Using it inflates offline metrics and fails in production.

## Dataset

* **Source:** Lending Club loans issued 2007-2014, public extract `loan_data_2007_2014.csv`
  (Kaggle). 466,285 loans × 74 columns. Not included in the repo (size, licence).
* **Snapshot:** the latest payment date in the file is January 2016. Loans issued in 2013-2014
  had not finished by then: only about 29% of 2014 loans have a final outcome.
* **Used:** resolved loans only. Bad rate is about 16% in the training years and 21% in
  2013-2014.
* **Features:** 34 (18 raw numeric, 4 categorical, 12 engineered), all from an explicit
  allow-list. [`docs/FEATURES.md`](docs/FEATURES.md) lists every feature and **the stage at which
  it becomes known**: application form, credit bureau, Lending Club underwriting, or Lending
  Club's own pricing (grade, sub-grade, interest rate).

### Bureau data: old vs new loans

Three credit-bureau totals (`tot_coll_amt`, `tot_cur_bal`, `total_rev_hi_lim`) are recorded
only for newer loans:

| Issue year | Fields missing |
|---|---|
| 2007-2011 | 100% |
| 2012 | 52.4% |
| 2013-2014 | 0% |

This is a change in what Lending Club recorded (from 2012Q4 for most loans), not a change in
borrowers: a missing value means *not reported*, not *zero balance*. Consequences: these fields
are missing for 73.8% of training loans but 0% of test loans; "missing" is confounded with loan
age; and a train period ending in 2011 cannot use them at all (the pipeline drops them and says
so). Dropping them costs only 0.002 test AUC (see Experiments in Results).
Full explanation: [`docs/FEATURES.md`](docs/FEATURES.md#old-vs-new-loans-bureau-data-availability).

## Workflow

```mermaid
flowchart LR
    A[Raw CSV] --> B[Target: keep resolved loans<br/>bad = charged off / default]
    B --> C[Out-of-time split<br/>train ≤ 2012 · valid 2013 · test 2014]
    C --> D[Features<br/>allow-list + engineered]
    D --> E[Train<br/>logistic baseline · CatBoost]
    E --> F[Validation 2013<br/>early stopping · profit cut-off]
    F --> G[Test 2014<br/>scored once]
    G --> H[Reports<br/>metrics · missing values · figures]
    F --> I[Saved model<br/>features + CatBoost + cut-off]
    I --> J[CLI batch scoring<br/>FastAPI /predict]
```

1. **Load and label.** Keep resolved loans; map statuses to bad / good (`configs/config.yaml`).
2. **Split by issue date.** Train ≤ Dec 2012, validate 2013, test 2014. No random split: the
   model will score future applicants.
3. **Build features.** Only allow-listed origination-time columns pass. Engineered features:
   term in months, employment years, credit history length, grade ordinals, income and balance
   ratios, term × rate. A unit test scrambles every post-origination column and checks that no
   feature changes.
4. **Train.** Logistic regression baseline and CatBoost; CatBoost early-stops on the 2013 data.
5. **Choose the cut-off** on 2013 by realised profit (`total_pymnt − funded_amnt`).
6. **Evaluate once on 2014.** Ranking metrics, cut-off metrics, profit vs approving everyone,
   missing-value comparison between splits.
7. **Save one object** (feature engineering + model + cut-off) so the API computes features
   exactly as training did.
8. **Analyse** in the Colab notebook: calibration, stability per quarter, PSI, SHAP, and two
   experiments (mature split, lender view without Lending Club pricing).

## Algorithms

| Model | Role | Details |
|---|---|---|
| Logistic regression | Baseline | Median imputation + missing-value indicators, standard scaling, one-hot categoricals, L2 (C = 0.1). Explainable bar the boosted model must beat. |
| **CatBoost** (gradient-boosted trees) | Champion | Depth 6, learning rate 0.05, up to 2,000 trees with early stopping (100 rounds) on 2013 AUC, native categorical handling, missing values handled natively. |
| Profit-based cut-off | Decision rule | Scans cut-offs on 2013 and keeps the one with the highest realised P&L of approved loans. |
| SHAP (CatBoost `ShapValues`) | Explanation | Global importance and per-applicant reason codes. |

Class imbalance (about 1 bad in 5) is handled by the cut-off choice, not by resampling, so the
predicted probabilities keep their meaning.

## Evaluation metrics

| Metric | What it answers |
|---|---|
| **AUC** | How well the score ranks bad loans above good ones (0.5 = random, 1 = perfect). |
| **Gini** = 2·AUC − 1 | The same, on the scale credit-risk teams usually report. |
| **KS** | Largest gap between the score distributions of bad and good loans. |
| **PR-AUC** | Ranking quality focused on the minority (bad) class. |
| **Brier score** | Mean squared error of the probabilities (calibration + sharpness). |
| Precision, recall, approval rate | Behaviour at the chosen cut-off. |
| **Realised P&L** | `total_pymnt − funded_amnt` of approved loans vs approving everyone. |
| Calibration, PSI, AUC per quarter | Whether probabilities and ranking hold over time. |

## Results

All numbers come from `notebooks/02_colab_run.ipynb` on `loan_data_2007_2014.csv` (run 2026-12-25). Full report: [`reports/metrics.md`](reports/metrics.md).

### Data used

| Split | Loans issued | Resolved loans | Bad rate |
|---|---|---|---|
| train | 2007-06 to 2012-12 | 90,074 | 16.1% |
| valid | 2013-01 to 2013-12 | 71,414 | 21.0% |
| test | 2014-01 to 2014-12 | 69,307 | 21.1% |

### Model performance (test = loans issued in 2014)

| Model | AUC | Gini | KS | PR-AUC | Brier |
|---|---|---|---|---|---|
| Logistic regression (baseline) | 0.690 | 0.380 | 0.276 | 0.359 | 0.155 |
| **CatBoost** | 0.696 | 0.391 | 0.285 | 0.364 | 0.154 |

### Decision policy

Cut-off chosen on 2013 by realised profit: reject if P(bad) ≥ 0.23. On 2014 this approves 71.9% of applicants and catches 47.9% of the loans that went bad (precision 0.360).

| Policy on 2014 loans | Approved | Realised P&L (total_pymnt − funded_amnt) |
|---|---|---|
| Approve everyone | 100% | -65,475,922 USD |
| CatBoost cut-off | 71.9% | -14,059,083 USD |

Uplift 51,416,839 USD, about 742 USD per applicant. Read the absolute P&L with care: resolved 2014 loans are mostly early defaults and early pay-offs (see Limitations).

### Experiments

| Experiment | Features | Test year | CatBoost AUC | CatBoost Gini | Logistic AUC |
|---|---|---|---|---|---|
| Main (investor view) | 34 | 2014 | 0.696 | 0.391 | 0.690 |
| Mature split | 29 | 2013 | 0.687 | 0.374 | 0.673 |
| Lender view (no LC grade / rate) | 27 | 2014 | 0.680 | 0.360 | 0.673 |
| Without late-reported bureau fields | 29 | 2014 | 0.694 | 0.388 | 0.692 |

* **Lender view:** removing Lending Club's grade, sub-grade, interest rate and listing type changes CatBoost test AUC by -0.015. That is how much of the score rests on Lending Club's own pricing; the rest comes from application and bureau data.
* **Without late-reported bureau fields:** dropping `tot_coll_amt`, `tot_cur_bal`, `total_rev_hi_lim` and their ratios changes CatBoost test AUC by -0.002.

### Stability and calibration

* AUC per issue quarter (validation and test years): 0.684 to 0.712.
* Score PSI, train → test: 0.049 (below 0.1 = stable).
* Test year: mean predicted P(bad) 18.4% vs observed bad rate 21.1%.

![ROC and calibration](reports/figures/roc_calibration.png)

![Stability by quarter](reports/figures/stability_by_quarter.png)

### Missing values: train vs test

| Feature | Train | Valid | Test |
|---|---|---|---|
| `tot_coll_amt` | 73.8% | 0.0% | 0.0% |
| `tot_cur_bal` | 73.8% | 0.0% | 0.0% |
| `total_rev_hi_lim` | 73.8% | 0.0% | 0.0% |
| `total_balance_to_income` | 73.8% | 0.0% | 0.0% |
| `revol_bal_to_limit` | 73.8% | 0.0% | 0.1% |
| `mths_since_last_delinq` | 60.8% | 56.6% | 49.7% |
| `emp_length_years` | 3.2% | 3.8% | 4.5% |

These three bureau totals were not recorded for older loans (a data-collection change, not zero balances), so they are missing for most training loans and present for test loans; see *Bureau data: old vs new loans* above.

First issue quarter in which the late-reported bureau fields are present for most loans: `tot_coll_amt` 2012Q4, `tot_cur_bal` 2012Q4, `total_rev_hi_lim` 2012Q4. Details: [`reports/missing_values_by_split.csv`](reports/missing_values_by_split.csv), [`reports/missing_values_by_quarter.csv`](reports/missing_values_by_quarter.csv), [`docs/FEATURES.md`](docs/FEATURES.md).

![Missing values by quarter](reports/figures/missing_by_quarter.png)

### What drives the score

Top features by mean |SHAP| on a 2014 sample: `term_x_int_rate`, `annual_inc`, `term_months`, `sub_grade_num`, `inq_last_6mths`, `int_rate`, `grade_num`, `purpose`.

![SHAP importance](reports/figures/shap_importance.png)

## Limitations

* **Immature test year.** Only about 29% of 2014 loans had finished by the January 2016
  snapshot. The resolved ones over-represent early defaults and early pay-offs, so the 2014 bad
  rate and P&L are not the long-run values. The mature-split experiment (test 2013) checks that
  the ranking result does not depend on this.
* **Probabilities need recalibration.** Ranking holds over time, but predicted probabilities
  are too low for the test year. Recalibrate on the latest resolved vintage before using them
  as absolute default rates (for pricing or expected loss).
* **Features reported only for newer loans.** `tot_coll_amt`, `tot_cur_bal`,
  `total_rev_hi_lim` and the ratios built on them are missing for most training loans and
  present for all test loans. "Missing" here means *not reported*, and it is confounded with
  loan age.
* **The default model and API are the investor view.** Grade, sub-grade and interest rate are
  outputs of Lending Club's own risk model, known only after Lending Club has priced a loan.
  Valid for an investor choosing among listed loans; a lender scoring raw applications must use
  the lender-view model ([`docs/API.md`](docs/API.md)).
* **CatBoost beats the baseline only slightly.** Most of the signal is already in
  grade / interest rate, which a linear model uses well.
* **No reject inference.** Only loans Lending Club approved are in the data.
* **P&L is simplified.** It ignores funding cost, servicing fees and the time value of money.
* **No fairness review.** Income, home ownership and purpose can correlate with protected
  attributes; a real deployment would need a fair-lending review.

More in [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

## Project structure

```
├── configs/
│   ├── config.yaml          # investor-view model: data, target, split, features, params, cut-off
│   ├── lender_view.yaml     # lender-view model: same without Lending Club pricing fields
│   └── demo.yaml            # same, pointed at synthetic data
├── src/credit_risk/
│   ├── data.py              # load, target definition, out-of-time split
│   ├── features.py          # allow-listed columns, engineered features, stage of each feature
│   ├── model.py             # CatBoost / logistic baseline + CreditRiskModel wrapper
│   ├── evaluate.py          # AUC, Gini, KS, PR-AUC, Brier, cut-off choice, P&L
│   ├── analysis.py          # missing values by split and by issue period
│   ├── train.py             # CLI: train, validate, save model + reports
│   ├── predict.py           # CLI: batch scoring
│   ├── api.py               # FastAPI: /health, /model-info, /predict
│   └── synthetic.py         # fake Lending Club-shaped data for tests and demo
├── tests/                   # leakage, feature stages, split, metrics, end-to-end, API
├── notebooks/
│   ├── 01_original_exploration.ipynb   # original EDA notebook (before the audit)
│   └── 02_colab_run.ipynb              # full run on real data: train, experiments, analysis
├── reports/                 # metrics, missing-value tables, experiment results, figures
├── docs/
│   ├── REVIEW.md            # audit of the original notebook
│   ├── FEATURES.md          # when each feature is known; old vs new loan bureau data
│   ├── API.md               # REST API: investor view vs lender view, endpoints, examples
│   └── MODEL_CARD.md        # intended use, data, limitations
└── Makefile, requirements*.txt, pyproject.toml
```

## How to run

```bash
git clone https://github.com/SubhaZx/credit-risk-prediction.git
cd credit-risk-prediction
python -m venv .venv && source .venv/bin/activate   # Linux / macOS; Windows: see below
make install          # pip install -r requirements-dev.txt && pip install -e .
make test             # unit tests, a few seconds, no data download needed
make demo             # full pipeline on synthetic data (metrics are meaningless)
```

**On Windows (PowerShell)** `make` is usually not installed, so run the same steps directly:

```powershell
git clone https://github.com/SubhaZx/credit-risk-prediction.git
cd credit-risk-prediction
python -m venv .venv
.venv\Scripts\Activate.ps1      # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements-dev.txt
pip install -e .
pytest -q                                                            # make test
python -m credit_risk.synthetic --output data/raw/synthetic_loans.csv   # make demo (1/2)
python -m credit_risk.train --config configs/demo.yaml                  # make demo (2/2)
python -m credit_risk.train --config configs/config.yaml                # make train
python -m credit_risk.train --config configs/lender_view.yaml           # make train-lender
uvicorn credit_risk.api:app --port 8000                                 # make serve
$env:MODEL_PATH = "models/model_lender_view.joblib"; uvicorn credit_risk.api:app --port 8000   # make serve-lender
```

To call the API from PowerShell, open `http://localhost:8000/docs` and use *Try it out*, or:

```powershell
$body = @{ loan_amnt = 12000; term = "36 months"; int_rate = 13.5; installment = 407.2
           grade = "C"; sub_grade = "C2"; emp_length = "5 years"; home_ownership = "RENT"
           annual_inc = 60000; verification_status = "Verified"; issue_d = "Jan-15"
           purpose = "debt_consolidation"; dti = 18.2; earliest_cr_line = "Mar-04"
           open_acc = 10; revol_bal = 15000; revol_util = 55.0; total_acc = 25 } | ConvertTo-Json
Invoke-RestMethod -Uri http://localhost:8000/predict -Method Post -ContentType "application/json" -Body $body
```

**On real data, in Colab:** open [`notebooks/02_colab_run.ipynb`](notebooks/02_colab_run.ipynb),
choose *Runtime → Run all*. It finds the CSV in Google Drive, trains, runs the experiments and
analysis, writes the Results section of this README and downloads `credit_risk_results.zip`
(README + reports).

**On real data, locally:** put `loan_data_2007_2014.csv` in `data/raw/`, then `make train` →
`models/model.joblib` and `reports/` (metrics, missing values).

**Score a file:** `python -m credit_risk.predict --input applications.csv --output scored.csv`

**Serve the model (REST API):**

> **The default API model is the investor view.** It needs Lending Club's `grade`, `sub_grade`,
> `int_rate` and `installment`, which exist only after Lending Club has priced a loan. Use it to
> decide whether to fund a **listed** loan, not to approve a fresh application. For raw
> applications, train and serve the **lender-view** model (`make train-lender`,
> `make serve-lender`). Every response says which view answered (`model_view`), and
> `GET /model-info` shows the loaded model's intended use and required fields.
> Full reference: [`docs/API.md`](docs/API.md).

```bash
make serve            # investor view on http://localhost:8000, interactive docs at /docs
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '{
  "loan_amnt": 12000, "term": "36 months", "int_rate": 13.5, "installment": 407.2,
  "grade": "C", "sub_grade": "C2", "emp_length": "5 years", "home_ownership": "RENT",
  "annual_inc": 60000, "verification_status": "Verified", "issue_d": "Jan-15",
  "purpose": "debt_consolidation", "dti": 18.2, "earliest_cr_line": "Mar-04",
  "open_acc": 10, "revol_bal": 15000, "revol_util": 55.0, "total_acc": 25}'
# {"prob_default": 0.127, "decision": "approve", "threshold": 0.23, "model_view": "investor", "model_version": "1.1.0"}

make serve-lender     # lender view: same request without grade / sub_grade / int_rate / installment
```

## Design decisions

| Decision | Why |
|---|---|
| Allow-list instead of drop-list for columns | A new or renamed raw column can never leak in by accident. |
| Stage recorded for every feature | Makes "is this known at decision time?" explicit and testable. |
| Out-of-time split | The model will score future applicants; a random split hides drift. |
| Keep only resolved loans | "Current" loans have no outcome yet. |
| CatBoost with native categoricals | Strong on tabular data, no one-hot explosion, handles missing values. |
| Logistic regression baseline | Explainable bar the boosted model must clearly beat. |
| Cut-off by realised profit, on validation | Accuracy or F1 at 0.5 is not what a lender optimises. |
| No row-level outlier removal | You cannot drop an applicant at scoring time. |

## Next steps

* Recalibrate probabilities on the latest resolved vintage (isotonic or Platt).
* Drop the late-reported bureau totals from the default model: they cost only 0.002 AUC and
  their missingness is confounded with loan age.
* Return SHAP reason codes from `/predict`.
* Hyperparameter search on the validation period.

## License

MIT, see [LICENSE](LICENSE).
