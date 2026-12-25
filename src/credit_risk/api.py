"""REST API for single-application scoring.

    uvicorn credit_risk.api:app --port 8000
    MODEL_PATH=models/model.joblib               (default: investor-view model)
    MODEL_PATH=models/model_lender_view.joblib   (lender-view model, no Lending Club grade / rate)

Which decision the API supports depends on the model it loads; see docs/API.md.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .features import FEATURE_SOURCE, PRICING_RAW_COLUMNS, STAGES
from .predict import load_model

DESCRIPTION = """
Scores one loan application: probability of default and approve / reject.

**Which model is served matters.**

* **Investor view (default, `models/model.joblib`).** Uses Lending Club's own `grade`,
  `sub_grade`, `int_rate` and `installment`. These exist only *after* Lending Club has priced
  the loan, i.e. for an investor deciding whether to fund a **listed** loan. They are **not**
  available for a fresh application that nobody has priced yet. Do not use this model to
  approve raw applications.
* **Lender view (`models/model_lender_view.joblib`).** Trained without Lending Club pricing and
  listing fields. Use it to score a raw application; the pricing fields may be left out.

`GET /model-info` says which view is loaded and which fields it needs. Every prediction
returns `model_view`.
"""

app = FastAPI(title="Credit Risk API", version=__version__, description=DESCRIPTION)

PRICING_NOTE = ("Lending Club pricing: known only after Lending Club has priced the loan. "
                "Required by the investor-view model, ignored (may be omitted) by the lender-view model.")


class LoanApplication(BaseModel):
    """One application, with Lending Club field names. See docs/FEATURES.md for when each is known."""

    # application form
    loan_amnt: float = Field(gt=0, examples=[12000])
    term: Literal[" 36 months", " 60 months", "36 months", "60 months"] = "36 months"
    emp_length: str | None = Field(default=None, examples=["5 years"])
    home_ownership: str = Field(examples=["RENT"])
    annual_inc: float = Field(gt=0, examples=[60000])
    purpose: str = Field(examples=["debt_consolidation"])
    issue_d: str = Field(pattern=r"^[A-Z][a-z]{2}-\d{2}$", examples=["Jan-15"],
                         description="Application month, 'Mon-YY'")
    # credit bureau
    earliest_cr_line: str = Field(pattern=r"^[A-Z][a-z]{2}-\d{2}$", examples=["Mar-04"])
    delinq_2yrs: float = 0
    inq_last_6mths: float = 0
    mths_since_last_delinq: float | None = None
    open_acc: float = Field(ge=0, examples=[10])
    pub_rec: float = 0
    revol_bal: float = Field(ge=0, examples=[15000])
    revol_util: float | None = Field(default=None, examples=[55.0])
    total_acc: float = Field(ge=0, examples=[25])
    acc_now_delinq: float = 0
    collections_12_mths_ex_med: float = 0
    tot_coll_amt: float | None = None
    tot_cur_bal: float | None = None
    total_rev_hi_lim: float | None = None
    # underwriting
    dti: float = Field(ge=0, examples=[18.2])
    verification_status: str = Field(examples=["Verified"])
    # Lending Club pricing / listing (investor view only)
    int_rate: float | None = Field(default=None, ge=0, le=40, examples=[13.5], description=PRICING_NOTE)
    installment: float | None = Field(default=None, gt=0, examples=[407.2], description=PRICING_NOTE)
    grade: Literal["A", "B", "C", "D", "E", "F", "G"] | None = Field(default=None, description=PRICING_NOTE)
    sub_grade: str | None = Field(default=None, pattern=r"^[A-G][1-5]$", examples=["C2"],
                                  description=PRICING_NOTE)
    initial_list_status: str | None = Field(default=None, examples=["f"],
                                            description="Lending Club listing type (w / f); investor view only")


class Prediction(BaseModel):
    prob_default: float
    decision: Literal["approve", "reject"]
    threshold: float
    model_view: Literal["investor", "lender"]
    model_version: str


@lru_cache(maxsize=1)
def get_model():
    return load_model(os.environ.get("MODEL_PATH", "models/model.joblib"))


def _model_or_503():
    try:
        return get_model()
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail="Model not trained yet") from e


@app.get("/health")
def health() -> dict:
    try:
        model = get_model()
    except FileNotFoundError:
        return {"status": "no_model"}
    return {"status": "ok", "model_view": model.view, "model_version": model.metadata.get("version")}


@app.get("/model-info")
def model_info() -> dict:
    """Which model is loaded, which decision it supports and which fields it needs."""
    model = _model_or_503()
    by_stage = {st: [f for f in model.feature_names if FEATURE_SOURCE[f][0] == st] for st in STAGES}
    use = ("Investor deciding whether to fund a loan Lending Club has already priced and listed. "
           "Not for raw applications: grade, sub_grade, int_rate and installment do not exist yet."
           if model.view == "investor" else
           "Lender scoring a raw application before any Lending Club pricing.")
    return {"model_view": model.view, "intended_use": use, "threshold": model.threshold,
            "model_version": model.metadata.get("version"), "n_features": len(model.feature_names),
            "features_by_stage": by_stage, "required_inputs": model.required_inputs}


@app.post("/predict", response_model=Prediction)
def predict(application: LoanApplication) -> Prediction:
    model = _model_or_503()
    data = application.model_dump()
    pricing = [c for c in PRICING_RAW_COLUMNS if c != "initial_list_status"]  # listing type defaults to "f"
    missing = [c for c in pricing if c in model.required_inputs and data.get(c) is None]
    if missing:
        raise HTTPException(status_code=422, detail=(
            f"The loaded {model.view}-view model needs Lending Club pricing fields {missing}. "
            "They exist only for loans Lending Club has already priced. To score a raw application, "
            "serve the lender-view model (MODEL_PATH=models/model_lender_view.joblib)."))
    if data.get("initial_list_status") is None:
        data["initial_list_status"] = "f"
    row = model.decide(pd.DataFrame([data])).iloc[0]
    return Prediction(prob_default=round(float(row["prob_default"]), 6), decision=row["decision"],
                      threshold=model.threshold, model_view=model.view,
                      model_version=str(model.metadata.get("version")))
