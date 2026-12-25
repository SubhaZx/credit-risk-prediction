import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from credit_risk.evaluate import choose_threshold, ks_statistic, portfolio_pnl, ranking_metrics


def test_ks_matches_scipy_definition():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    p = np.clip(rng.normal(0.3 + 0.2 * y, 0.15), 0, 1)
    from scipy.stats import ks_2samp

    assert ks_statistic(y, p) == pytest.approx(ks_2samp(p[y == 1], p[y == 0]).statistic)


def test_perfect_and_random_scores():
    y = np.array([0, 0, 1, 1])
    assert ks_statistic(y, [0.1, 0.2, 0.8, 0.9]) == 1.0
    m = ranking_metrics(y, [0.1, 0.2, 0.8, 0.9])
    assert m["gini"] == pytest.approx(2 * roc_auc_score(y, [0.1, 0.2, 0.8, 0.9]) - 1)


def test_portfolio_pnl_counts_only_approved_loans():
    pnl = np.array([100.0, 100.0, -1000.0])
    res = portfolio_pnl([0.1, 0.2, 0.9], pnl, threshold=0.5)
    assert res["pnl_with_model"] == 200
    assert res["pnl_approve_all"] == -800
    assert res["pnl_uplift"] == 1000


def test_profit_threshold_rejects_the_loss_maker():
    y = np.array([0, 0, 1])
    t = choose_threshold(y, [0.1, 0.2, 0.9], "max_profit", np.array([100.0, 100.0, -1000.0]))
    assert 0.2 < t <= 0.9
