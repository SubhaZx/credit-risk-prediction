# Audit of the original notebook

This is a review of the first version of the project (now kept as
`notebooks/01_original_exploration.ipynb`), done the way a reviewer or hiring
manager would read it. Each point was checked against the code. Cell names
(`CELL x.y`) refer to the cells in that notebook.

The refactored pipeline in `src/credit_risk/` fixes every item marked **Fixed**.

## 1. Methodology issues (these change the results)

| # | Issue | Where | Why it matters | Status |
|---|---|---|---|---|
| 1 | **Leakage still present.** `last_credit_pull_d` (a date string, so it gets one-hot encoded) and `total_rec_late_fee` are never dropped. Both are recorded after the loan is issued and are strongly tied to default. | CELL 3A.3 drop lists | The reported AUC 0.798 is almost certainly inflated. | **Fixed**: allow-list of origination-time columns (`features.py`) + a test that scrambles every post-origination column and checks features do not change. |
| 2 | **Random split** (`train_test_split(..., stratify=y)`) instead of an out-of-time split. | CELL 3B.1 | A credit model scores *future* applicants. A random split mixes 2014 loans into training and 2008 loans into test, which hides drift. | **Fixed**: train ≤ 2012, validate 2013, test 2014 (`configs/config.yaml`). |
| 3 | **Outliers removed from the whole data before the split** (3×IQR on income, DTI, etc.). | CELL 3A.4 | The test set is cleaned too, so it is easier than real traffic. In production you cannot drop an applicant you do not like the look of. | **Fixed**: no rows are dropped; CatBoost is robust to extreme values and the baseline uses scaling. |
| 4 | **Test set used for model selection.** 5 models × 4 imbalance strategies are compared on `X_test`, then the champion is picked. | CELL 4.2, 4.3 | Test is no longer "unseen", so the final numbers are optimistic. | **Fixed**: choices are made on the 2013 validation period; 2014 test is scored once. |
| 5 | **Threshold tuned on a different model.** The threshold search trains an XGBoost model, but the champion is CatBoost. | CELL 4.4 | The chosen cut-off does not belong to the deployed model. | **Fixed**: threshold is picked for the champion, on validation, by realised profit (or F1). |
| 6 | **Imbalance experiment bug.** `model.set_params(class_weight='balanced')` changes the model in place, so the SMOTE/ADASYN runs that follow still have balanced class weights. | CELL 4.2 | The strategy comparison is not apples to apples. | Removed (CatBoost + threshold choice replaces resampling). |
| 7 | **"10-fold CV stability" is not cross-validation.** The already trained model is scored on 10 folds of the full data, ~90% of which it was trained on. | CELL 6.0 | "Gini std < 0.03" says nothing about stability. | **Fixed**: stability is reported per grade on the test period; per-vintage checks are easy to add. |
| 8 | **Segment analysis by `grade` silently does nothing.** `grade` was dropped in CELL 3A.3, and the loop skips missing columns. | CELL 6.0 | README claims performance was checked "across all loan grades". | **Fixed**: `test_by_grade` in `reports/metrics.json`. |
| 9 | **PSI between random train and test** is close to 0 by construction. | CELL 6.2 | Population stability only means something across time. | Out-of-time split makes this meaningful (not yet re-implemented). |
| 10 | **Target definition is asymmetric.** "Does not meet the credit policy. Status:Charged Off" counts as bad, but "... Status:Fully Paid" is dropped. "Late (31-120 days)" counts as bad although the loan is not resolved. | CELL 3A.1 | Pushes the bad rate up and mixes unresolved loans into the label. | **Fixed**: only resolved loans; both "does not meet policy" variants kept (configurable). |

## 2. Claims in the old README that the code does not support

* **"Financial value add of $40,430,816"**: loss is the *full* loan amount for every default (ignores
  the payments made before charge-off and recoveries); profit is `int_rate × loan_amnt` (one
  year of flat interest, ignoring the 36/60 month term and amortisation). The "approve
  everything" baseline of −$40M on ~10% of the data does not match Lending Club's actual
  history. **Fixed**: business impact now uses *realised* cash flows,
  `total_pymnt − funded_amnt`, on the test period (these columns are only used for scoring
  decisions, never as features). Funding cost and fees are still ignored and this is stated.
* **Tuning table with 4 models**: in the code, Logistic Regression, LightGBM and XGBoost are
  commented out of the tuning dict; only CatBoost is tuned (CELL 4.5).
* **All metric tables**: the notebook has no saved outputs, so none of the numbers can be
  checked from the repository. The new pipeline writes `reports/metrics.json` and
  `reports/metrics.md` on every run.
* **"funded_amnt is leakage"** (old `plan.md`): it is not; it is set when the loan is issued.
  The real leaks were the ones in item 1.

## 3. Engineering gaps

* One 2,600-line notebook; no package, no functions to import.
* Hard-coded Google Drive paths (CELL 5.3) and two different champion file names
  (`champion_model_CatBoost.joblib` vs `tuned_model_CatBoost.joblib`).
* Preprocessed arrays saved as `.npy` separately from the model, so serving would have to
  re-implement feature engineering (training-serving skew).
* Every cell wrapped in `try/except: print(...)`, so failures are silent and later cells run
  on stale variables.
* No `requirements.txt`, placeholder clone URL, no tests, no way to score a new applicant.

**Fixed**: `src/` package, YAML config, one saved object that contains feature engineering +
model + threshold, CLI for training and batch scoring, FastAPI service,
pytest test suite, GitHub Actions CI.

## 4. What needs a re-run

The dataset is not in the repository. After placing `loan_data_2007_2014.csv` in `data/raw/`,
run `make train`. Expect **lower** AUC/Gini than the old README: that is the leakage and the
random split being removed, and it is the honest number. Update the README results table
from `reports/metrics.md`.
