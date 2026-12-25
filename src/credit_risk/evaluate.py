"""Model metrics and a transparent business (P&L) evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def ks_statistic(y_true, y_score) -> float:
    """Max distance between the score CDFs of bad and good loans."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    thresholds = np.unique(y_score)
    bad = np.sort(y_score[y_true == 1])
    good = np.sort(y_score[y_true == 0])
    cdf_bad = np.searchsorted(bad, thresholds, side="right") / len(bad)
    cdf_good = np.searchsorted(good, thresholds, side="right") / len(good)
    return float(np.max(np.abs(cdf_bad - cdf_good)))


def ranking_metrics(y_true, y_score) -> dict[str, float]:
    auc = roc_auc_score(y_true, y_score)
    return {
        "auc": float(auc),
        "gini": float(2 * auc - 1),
        "ks": ks_statistic(y_true, y_score),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "brier": float(brier_score_loss(y_true, y_score)),
        "bad_rate": float(np.mean(y_true)),
        "n": len(y_true),
    }


def threshold_metrics(y_true, y_score, threshold: float) -> dict[str, float]:
    """Metrics for the 'reject if P(bad) >= threshold' decision."""
    y_pred = (np.asarray(y_score) >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "precision_bad": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_bad": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_bad": float(f1_score(y_true, y_pred, zero_division=0)),
        "approval_rate": float(1 - y_pred.mean()),
    }


def realised_pnl(df: pd.DataFrame) -> pd.Series | None:
    """Realised profit or loss per loan from the investor's side: total paid back - amount funded.

    Uses columns recorded AFTER the loan ended. That is fine here: they are used only to
    score decisions, never as model inputs. Ignores funding cost, servicing fees and
    time value of money, so treat the result as a relative comparison, not a forecast.
    """
    if {"total_pymnt", "funded_amnt"}.issubset(df.columns):
        return (df["total_pymnt"] - df["funded_amnt"]).astype(float)
    return None


def portfolio_pnl(y_score, pnl: pd.Series, threshold: float) -> dict[str, float]:
    """Compare 'approve loans with P(bad) < threshold' with 'approve everything'."""
    pnl = np.asarray(pnl, dtype=float)
    approve = np.asarray(y_score) < threshold
    with_model = float(pnl[approve].sum())
    approve_all = float(pnl.sum())
    return {
        "pnl_approve_all": approve_all,
        "pnl_with_model": with_model,
        "pnl_uplift": with_model - approve_all,
        "pnl_uplift_per_loan": (with_model - approve_all) / len(pnl),
        "approved_loans": int(approve.sum()),
        "total_loans": len(pnl),
    }


def choose_threshold(y_true, y_score, strategy: str, pnl: pd.Series | None = None) -> float:
    """Pick the cut-off on the VALIDATION set (never on test)."""
    candidates = np.round(np.arange(0.02, 0.99, 0.01), 2)
    y_score = np.asarray(y_score)
    if strategy == "max_profit":
        if pnl is None:
            raise ValueError("max_profit needs total_pymnt and funded_amnt; use max_f1 instead")
        pnl = np.asarray(pnl, dtype=float)
        scores = [pnl[y_score < t].sum() for t in candidates]
    elif strategy == "max_f1":
        scores = [f1_score(y_true, (y_score >= t).astype(int), zero_division=0) for t in candidates]
    else:
        raise ValueError(f"Unknown threshold strategy: {strategy}")
    return float(candidates[int(np.argmax(scores))])


def metrics_by_group(y_true, y_score, groups: pd.Series, min_size: int = 200) -> pd.DataFrame:
    """AUC/Gini per segment (e.g. per issue year or per grade) to check stability."""
    frame = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(y_score), "g": np.asarray(groups)})
    rows = []
    for g, part in frame.groupby("g"):
        if len(part) >= min_size and part["y"].nunique() == 2:
            auc = roc_auc_score(part["y"], part["p"])
            rows.append({"group": g, "n": len(part), "bad_rate": part["y"].mean(),
                         "auc": auc, "gini": 2 * auc - 1})
    return pd.DataFrame(rows)
