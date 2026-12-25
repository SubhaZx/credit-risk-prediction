"""End-to-end: train on synthetic data, reload, score, serve."""

import json
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from credit_risk.predict import load_model
from credit_risk.train import run


def test_train_save_load_predict(raw_loans, config):
    report = run(config, raw=raw_loans)
    assert Path(config["output"]["model_path"]).exists()
    saved = json.loads((Path(config["output"]["report_dir"]) / "metrics.json").read_text())
    assert saved["models"]["catboost"]["test"]["n"] > 0
    assert 0 < report["threshold"]["value"] < 1

    model = load_model(config["output"]["model_path"])
    p = model.predict_proba(raw_loans.head(50))
    assert p.shape == (50,)
    assert np.all((p >= 0) & (p <= 1))
    assert set(model.decide(raw_loans.head(50))["decision"]) <= {"approve", "reject"}


def test_api_predict(raw_loans, config, monkeypatch):
    run(config, raw=raw_loans)
    monkeypatch.setenv("MODEL_PATH", config["output"]["model_path"])
    from credit_risk import api

    api.get_model.cache_clear()
    client = TestClient(api.app)
    assert client.get("/health").json()["status"] == "ok"

    payload = {
        "loan_amnt": 12000, "term": "36 months", "int_rate": 13.5, "installment": 407.2,
        "grade": "C", "sub_grade": "C2", "emp_length": "5 years", "home_ownership": "RENT",
        "annual_inc": 60000, "verification_status": "Verified", "issue_d": "Jan-15",
        "purpose": "debt_consolidation", "dti": 18.2, "earliest_cr_line": "Mar-04",
        "open_acc": 10, "revol_bal": 15000, "revol_util": 55.0, "total_acc": 25,
    }
    r = client.post("/predict", json=payload)
    assert r.status_code == 200, r.text
    body = r.json()
    assert 0 <= body["prob_default"] <= 1
    assert body["decision"] in {"approve", "reject"}
    assert body["model_view"] == "investor"
    assert client.get("/model-info").json()["model_view"] == "investor"

    # The investor-view model must refuse an application that has not been priced yet.
    unpriced = {k: v for k, v in payload.items() if k not in ("grade", "sub_grade", "int_rate", "installment")}
    r = client.post("/predict", json=unpriced)
    assert r.status_code == 422 and "lender-view" in r.text

    bad = dict(payload, sub_grade="Z9")
    assert client.post("/predict", json=bad).status_code == 422
    api.get_model.cache_clear()


def test_api_lender_view_scores_unpriced_application(raw_loans, config, monkeypatch):
    config["features"] = {"exclude_stages": ["lc_pricing", "lc_listing"], "exclude": []}
    run(config, raw=raw_loans)
    monkeypatch.setenv("MODEL_PATH", config["output"]["model_path"])
    from credit_risk import api

    api.get_model.cache_clear()
    client = TestClient(api.app)
    info = client.get("/model-info").json()
    assert info["model_view"] == "lender"
    assert "int_rate" not in info["required_inputs"] and "grade" not in info["required_inputs"]
    payload = {
        "loan_amnt": 12000, "term": "36 months", "emp_length": "5 years", "home_ownership": "RENT",
        "annual_inc": 60000, "verification_status": "Verified", "issue_d": "Jan-15",
        "purpose": "debt_consolidation", "dti": 18.2, "earliest_cr_line": "Mar-04",
        "open_acc": 10, "revol_bal": 15000, "revol_util": 55.0, "total_acc": 25,
    }
    r = client.post("/predict", json=payload)
    assert r.status_code == 200, r.text
    assert r.json()["model_view"] == "lender"
    api.get_model.cache_clear()
