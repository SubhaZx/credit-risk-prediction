import copy

import pytest

from credit_risk.config import load_config
from credit_risk.synthetic import make_synthetic_loans


@pytest.fixture(scope="session")
def raw_loans():
    return make_synthetic_loans(n=3000, seed=0)


@pytest.fixture
def config(tmp_path):
    cfg = copy.deepcopy(load_config())
    cfg["model"]["catboost"].update(iterations=60, early_stopping_rounds=20)
    cfg["output"]["model_path"] = str(tmp_path / "model.joblib")
    cfg["output"]["report_dir"] = str(tmp_path / "reports")
    return cfg
