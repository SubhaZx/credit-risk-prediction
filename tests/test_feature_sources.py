from pathlib import Path

import pytest

from credit_risk import train
from credit_risk.analysis import first_reported_period, missing_by_period
from credit_risk.features import (
    CATEGORICAL_FEATURES,
    FEATURE_SOURCE,
    FEATURES,
    STAGES,
    select_features,
)
from credit_risk.predict import load_model

DOC = Path(__file__).resolve().parents[1] / "docs" / "FEATURES.md"


def test_every_feature_has_a_documented_source():
    assert set(FEATURE_SOURCE) == set(FEATURES)
    assert {stage for stage, _ in FEATURE_SOURCE.values()} <= set(STAGES)


def test_features_doc_lists_every_feature():
    text = DOC.read_text(encoding="utf-8")
    missing = [f for f in FEATURES if f"`{f}`" not in text]
    assert not missing, f"docs/FEATURES.md does not mention {missing}"


def test_lender_view_drops_lending_club_pricing():
    numeric, categorical = select_features(exclude_stages=["lc_pricing", "lc_listing"])
    used = set(numeric) | set(categorical)
    for f in ("int_rate", "grade_num", "sub_grade_num", "installment", "term_x_int_rate",
              "installment_to_monthly_income", "initial_list_status"):
        assert f not in used
    assert "annual_inc" in used and "tot_cur_bal" in used
    assert set(categorical) == set(CATEGORICAL_FEATURES) - {"initial_list_status"}


def test_unknown_stage_or_feature_is_an_error():
    with pytest.raises(ValueError):
        select_features(exclude_stages=["typo"])
    with pytest.raises(ValueError):
        select_features(exclude=["not_a_feature"])


def test_missing_by_period_finds_when_fields_start(raw_loans):
    table = missing_by_period(raw_loans, ["tot_cur_bal"], "issue_d", "Q")
    assert table.loc["2010Q1", "tot_cur_bal"] == 1.0
    assert table.loc["2013Q1", "tot_cur_bal"] == 0.0
    assert first_reported_period(table, "tot_cur_bal") == "2012Q3"


def test_training_without_pricing_features(raw_loans, config):
    config["features"] = {"exclude_stages": ["lc_pricing", "lc_listing"], "exclude": []}
    report = train.run(config, raw=raw_loans)
    assert "int_rate" not in report["features"]["used"]
    assert report["missing_values"]["first_reported_quarter"]["tot_cur_bal"] == "2012Q3"
    model = load_model(config["output"]["model_path"])
    assert model.feature_names == report["features"]["used"]
    p = model.predict_proba(raw_loans.head(20))
    assert ((p >= 0) & (p <= 1)).all()


def test_features_never_observed_in_training_are_dropped(raw_loans, config):
    # Synthetic bureau totals start in 2012Q3, so a train period ending 2011 never sees them.
    config["split"] = {"train_end": "2011-12-31", "valid_end": "2012-12-31"}
    report = train.run(config, raw=raw_loans)
    dropped = set(report["features"]["dropped_never_observed"])
    assert {"tot_coll_amt", "tot_cur_bal", "total_rev_hi_lim"} <= dropped
    assert not dropped & set(report["features"]["used"])


def test_lender_view_config_drops_pricing_stages():
    from credit_risk.config import load_config
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "lender_view.yaml")
    assert set(cfg["features"]["exclude_stages"]) == {"lc_pricing", "lc_listing"}
    assert cfg["output"]["model_path"] != load_config()["output"]["model_path"]
