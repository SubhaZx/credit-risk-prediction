# REST API

FastAPI service that scores one loan application: probability of default and approve / reject.
Interactive docs at `http://localhost:8000/docs` once it is running. The `make` commands below
are for Linux / macOS; on Windows use the plain commands in the README (*How to run*).

## Which model, which decision

The API serves whichever model `MODEL_PATH` points to. The two models answer **different
business questions**, because they assume different information is available.

| | Investor view (default) | Lender view |
|---|---|---|
| Model file | `models/model.joblib` | `models/model_lender_view.joblib` |
| Train with | `make train` (`configs/config.yaml`) | `make train-lender` (`configs/lender_view.yaml`) |
| Serve with | `make serve` | `make serve-lender` |
| Decision supported | An investor decides whether to fund a loan that Lending Club has **already priced and listed** | A lender decides on a **raw application** that nobody has priced yet |
| Uses `grade`, `sub_grade`, `int_rate`, `installment`, `initial_list_status` | **Yes** (required) | No (ignored, may be omitted) |
| Features | 34 | 27 |

### Why this matters

`grade`, `sub_grade` and `int_rate` are **outputs of Lending Club's own risk model**, and
`installment` is computed from the rate. They exist only *after* Lending Club has assessed the
application. A fresh application has none of them.

* Using the **investor-view** model on a raw application is not possible without inventing
  these fields, and would be circular (scoring risk with another model's risk score). The API
  refuses such a request with HTTP 422 and says which fields are missing.
* The **lender-view** model is trained without them (application form, credit bureau and
  underwriting fields only). Its test AUC is lower than the investor view's; the README
  *Results* section shows by how much.

See [`FEATURES.md`](FEATURES.md) for the stage at which every feature becomes known.

## Endpoints

### `GET /health`

```json
{"status": "ok", "model_view": "investor", "model_version": "1.1.0"}
```

`{"status": "no_model"}` if the model file does not exist yet.

### `GET /model-info`

Which model is loaded, its intended use, cut-off, features grouped by stage, and the input
fields it requires.

```json
{
  "model_view": "investor",
  "intended_use": "Investor deciding whether to fund a loan Lending Club has already priced and listed. Not for raw applications: ...",
  "threshold": 0.23,
  "model_version": "1.1.0",
  "n_features": 34,
  "features_by_stage": {"application": ["loan_amnt", "..."], "bureau": ["..."], "underwriting": ["dti", "verification_status"], "lc_pricing": ["int_rate", "..."], "lc_listing": ["initial_list_status"]},
  "required_inputs": ["loan_amnt", "int_rate", "..."]
}
```

### `POST /predict`

Request body: one application with Lending Club field names.

| Group | Fields | Required? |
|---|---|---|
| Application form | `loan_amnt`, `term`, `emp_length`, `home_ownership`, `annual_inc`, `purpose`, `issue_d` | `loan_amnt`, `home_ownership`, `annual_inc`, `purpose`, `issue_d` |
| Credit bureau | `earliest_cr_line`, `open_acc`, `revol_bal`, `total_acc`, `revol_util`, `delinq_2yrs`, `inq_last_6mths`, `mths_since_last_delinq`, `pub_rec`, `acc_now_delinq`, `collections_12_mths_ex_med`, `tot_coll_amt`, `tot_cur_bal`, `total_rev_hi_lim` | `earliest_cr_line`, `open_acc`, `revol_bal`, `total_acc`; others default to 0 or missing |
| Underwriting | `dti`, `verification_status` | yes |
| Lending Club pricing | `grade`, `sub_grade`, `int_rate`, `installment` | **investor view only** |
| Lending Club listing | `initial_list_status` | optional (defaults to `f`) |

Response:

```json
{"prob_default": 0.127165, "decision": "approve", "threshold": 0.23,
 "model_view": "investor", "model_version": "1.1.0"}
```

`decision` is `reject` when `prob_default >= threshold`. The cut-off was chosen on 2013 loans
by realised profit (see README).

### Examples

Investor view, a listed loan with Lending Club pricing:

```bash
make serve
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '{
  "loan_amnt": 12000, "term": "36 months", "int_rate": 13.5, "installment": 407.2,
  "grade": "C", "sub_grade": "C2", "emp_length": "5 years", "home_ownership": "RENT",
  "annual_inc": 60000, "verification_status": "Verified", "issue_d": "Jan-15",
  "purpose": "debt_consolidation", "dti": 18.2, "earliest_cr_line": "Mar-04",
  "open_acc": 10, "revol_bal": 15000, "revol_util": 55.0, "total_acc": 25}'
```

The same request without `grade`, `sub_grade`, `int_rate` and `installment` returns **422**
from the investor-view model:

```json
{"detail": "The loaded investor-view model needs Lending Club pricing fields ['int_rate', 'installment', 'grade', 'sub_grade']. They exist only for loans Lending Club has already priced. To score a raw application, serve the lender-view model (MODEL_PATH=models/model_lender_view.joblib)."}
```

Lender view, a raw application:

```bash
make serve-lender
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '{
  "loan_amnt": 12000, "term": "36 months", "emp_length": "5 years", "home_ownership": "RENT",
  "annual_inc": 60000, "verification_status": "Verified", "issue_d": "Jan-15",
  "purpose": "debt_consolidation", "dti": 18.2, "earliest_cr_line": "Mar-04",
  "open_acc": 10, "revol_bal": 15000, "revol_util": 55.0, "total_acc": 25}'
# {"prob_default": ..., "decision": "...", "threshold": ..., "model_view": "lender", "model_version": "1.1.0"}
```

## Notes

* Fields `tot_coll_amt`, `tot_cur_bal`, `total_rev_hi_lim` may be sent as `null`. The model
  was trained on data where they are missing for loans issued before late 2012 (see
  [`FEATURES.md`](FEATURES.md)); new applications should send real values when available.
* The model object contains feature engineering, the estimator and the cut-off, so the API
  computes features exactly as training did.
* Not a production service: no authentication, no rate limiting, no monitoring.
