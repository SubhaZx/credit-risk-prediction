"""Train, validate out-of-time, and save the model.

    python -m credit_risk.train --config configs/config.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

from . import __version__
from .analysis import LATE_REPORTED, first_reported_period, missing_by_period, missing_by_split
from .config import load_config
from .data import TARGET, load_raw, make_target, parse_issue_date, time_split
from .evaluate import (
    choose_threshold,
    metrics_by_group,
    portfolio_pnl,
    ranking_metrics,
    realised_pnl,
    threshold_metrics,
)
from .features import build_features, select_features
from .model import CreditRiskModel, make_catboost, make_logistic_baseline

log = logging.getLogger("credit_risk.train")


def _describe(name: str, df: pd.DataFrame, date_col: str) -> dict:
    dates = parse_issue_date(df[date_col])
    return {"split": name, "n": len(df), "bad_rate": round(float(df[TARGET].mean()), 4),
            "from": str(dates.min().date()), "to": str(dates.max().date())}


def run(config: dict, raw: pd.DataFrame | None = None) -> dict:
    seed = config["model"]["random_seed"]
    date_col = config["data"]["date_col"]

    if raw is None:
        raw = load_raw(config["data"]["raw_path"])
    df = make_target(raw, config["target"]["bad_statuses"], config["target"]["good_statuses"])
    train, valid, test = time_split(df, date_col, **config["split"])
    splits = [_describe(n, d, date_col) for n, d in (("train", train), ("valid", valid), ("test", test))]
    for s in splits:
        log.info("split %s", s)

    feat_cfg = config.get("features") or {}
    numeric, categorical = select_features(feat_cfg.get("exclude_stages") or [],
                                           feat_cfg.get("exclude") or [])
    # A feature that is never observed in the training period cannot be learned (e.g. bureau
    # totals Lending Club did not report before mid-2012): drop it explicitly and say so.
    observed = build_features(train)[numeric].notna().any()
    never_observed = [f for f in numeric if not observed[f]]
    if never_observed:
        log.warning("dropping features with no values in the training period: %s", never_observed)
        numeric = [f for f in numeric if f not in never_observed]
    features = numeric + categorical
    log.info("training on %d features", len(features))

    X_train, X_valid, X_test = (build_features(d)[features] for d in (train, valid, test))
    y_train, y_valid, y_test = train[TARGET], valid[TARGET], test[TARGET]

    # Data quality: missing values per split, and per issue quarter for late-reported fields.
    missing = missing_by_split({"train": X_train, "valid": X_valid, "test": X_test}, min_share=0.001)
    by_quarter = missing_by_period(df, LATE_REPORTED, date_col, "Q")

    # Baseline: simple, explainable, and the bar the boosted model must clearly beat.
    baseline = make_logistic_baseline(config["model"]["logistic_regression"], seed, numeric, categorical)
    baseline.fit(X_train, y_train)

    # Champion: CatBoost, early-stopped on the validation period.
    champion = make_catboost(config["model"]["catboost"], seed, categorical)
    champion.fit(X_train, y_train, eval_set=(X_valid, y_valid))
    log.info("catboost best iteration: %s", champion.get_best_iteration())

    # Cut-off chosen on validation only; test is touched once, at the end.
    strategy = config["threshold"]["strategy"]
    valid_pnl = realised_pnl(valid)
    if strategy == "max_profit" and valid_pnl is None:
        log.warning("P&L columns missing, falling back to max_f1 threshold")
        strategy = "max_f1"
    p_valid = champion.predict_proba(X_valid[features])[:, 1]
    threshold = choose_threshold(y_valid, p_valid, strategy, valid_pnl)

    report: dict = {"version": __version__, "trained_at": datetime.now(timezone.utc).isoformat(),
                    "splits": splits, "threshold": {"strategy": strategy, "value": threshold},
                    "features": {"n": len(features), "excluded_stages": feat_cfg.get("exclude_stages") or [],
                                 "excluded": feat_cfg.get("exclude") or [],
                                 "dropped_never_observed": never_observed, "used": features},
                    "missing_values": {
                        "by_split": missing.reset_index(names="feature").to_dict(orient="records"),
                        "first_reported_quarter": {c: first_reported_period(by_quarter, c)
                                                   for c in LATE_REPORTED if c in by_quarter},
                    },
                    "models": {}}
    test_pnl = realised_pnl(test)
    for name, est in (("logistic_regression", baseline), ("catboost", champion)):
        p_test = est.predict_proba(X_test[features])[:, 1]
        entry = {
            "valid": ranking_metrics(y_valid, est.predict_proba(X_valid[features])[:, 1]),
            "test": ranking_metrics(y_test, p_test),
        }
        if name == "catboost":
            entry["test_at_threshold"] = threshold_metrics(y_test, p_test, threshold)
            if test_pnl is not None:
                entry["test_portfolio_pnl"] = portfolio_pnl(p_test, test_pnl, threshold)
            by_grade = metrics_by_group(y_test, p_test, test["grade"].to_numpy())
            entry["test_by_grade"] = by_grade.round(4).to_dict(orient="records")
            importances = pd.Series(champion.get_feature_importance(), index=features)
            entry["feature_importance_top15"] = (
                importances.sort_values(ascending=False).head(15).round(2).to_dict()
            )
        report["models"][name] = entry

    model = CreditRiskModel(
        estimator=champion,
        threshold=threshold,
        features=features,
        metadata={"version": __version__, "features": features, "splits": splits,
                  "test_metrics": report["models"]["catboost"]["test"]},
    )
    model_path = Path(config["output"]["model_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    report_dir = Path(config["output"]["report_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "metrics.json").write_text(json.dumps(report, indent=2, default=str))
    (report_dir / "metrics.md").write_text(to_markdown(report))
    missing.to_csv(report_dir / "missing_values_by_split.csv", index_label="feature")
    by_quarter.to_csv(report_dir / "missing_values_by_quarter.csv")
    log.info("saved model to %s and reports to %s", model_path, report_dir)
    return report


def usd(x: float, decimals: int = 0) -> str:
    """Money as '-1,234 USD'. No '$': Markdown renderers treat $...$ as maths."""
    return f"{x:,.{decimals}f} USD"


def to_markdown(report: dict) -> str:
    lines = ["# Training report", "", f"Generated {report['trained_at']} (v{report['version']})", "",
             "## Data splits (out-of-time)", "", "| split | n | bad rate | from | to |",
             "|---|---|---|---|---|"]
    lines += [f"| {s['split']} | {s['n']:,} | {s['bad_rate']:.2%} | {s['from']} | {s['to']} |"
              for s in report["splits"]]
    lines += ["", "## Test metrics", "", "| model | AUC | Gini | KS | PR-AUC | Brier |",
              "|---|---|---|---|---|---|"]
    for name, m in report["models"].items():
        t = m["test"]
        lines.append(f"| {name} | {t['auc']:.4f} | {t['gini']:.4f} | {t['ks']:.4f} | "
                     f"{t['pr_auc']:.4f} | {t['brier']:.4f} |")
    cb = report["models"]["catboost"]
    th = cb["test_at_threshold"]
    lines += ["", f"## Decision threshold ({report['threshold']['strategy']}, chosen on validation)", "",
              (f"Reject if P(bad) >= {th['threshold']:.2f}: precision {th['precision_bad']:.3f}, "
               f"recall {th['recall_bad']:.3f}, F1 {th['f1_bad']:.3f}, "
               f"approval rate {th['approval_rate']:.1%}")]
    if "test_portfolio_pnl" in cb:
        p = cb["test_portfolio_pnl"]
        lines += ["", "## Realised P&L on test loans (total_pymnt - funded_amnt)", "",
                  f"- Approve all: {usd(p['pnl_approve_all'])}",
                  (f"- With model: {usd(p['pnl_with_model'])} "
                   f"({p['approved_loans']:,} of {p['total_loans']:,} loans approved)"),
                  f"- Uplift: {usd(p['pnl_uplift'])} ({usd(p['pnl_uplift_per_loan'], 2)} per applicant)",
                  "", "Ignores funding cost, servicing fees and time value of money."]
    mv = report.get("missing_values")
    if mv and mv["by_split"]:
        lines += ["", "## Missing values (share of rows)", "", "| feature | train | valid | test |",
                  "|---|---|---|---|"]
        lines += [f"| {r['feature']} | {r['train']:.1%} | {r['valid']:.1%} | {r['test']:.1%} |"
                  for r in mv["by_split"]]
        first = {c: q for c, q in mv["first_reported_quarter"].items()}
        if first:
            lines += ["", "First issue quarter in which each late-reported bureau field is present "
                          "for most loans: " + ", ".join(f"`{c}` {q}" for c, q in first.items()) + "."]
    feats = report.get("features")
    if feats and (feats["excluded_stages"] or feats["excluded"] or feats.get("dropped_never_observed")):
        lines += ["", (f"Features: {feats['n']} used; excluded stages {feats['excluded_stages']}, "
                       f"excluded features {feats['excluded']}, dropped because never observed in "
                       f"training {feats.get('dropped_never_observed', [])}.")]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="path to config YAML")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    report = run(load_config(args.config))
    print(to_markdown(report))


if __name__ == "__main__":
    main()
