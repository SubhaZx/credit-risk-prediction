"""Model wrapper: raw application data in, probability of default out.

Feature engineering lives inside the saved object, so training and serving can
never drift apart (no 'training-serving skew').
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import (
    CATEGORICAL_FEATURES,
    FEATURE_SOURCE,
    FEATURES,
    NUMERIC_FEATURES,
    build_features,
    required_raw_columns,
)


def make_catboost(params: dict[str, Any], seed: int,
                  categorical: list[str] | None = None) -> CatBoostClassifier:
    params = dict(params)
    early_stopping = params.pop("early_stopping_rounds", None)
    return CatBoostClassifier(
        **params,
        random_seed=seed,
        eval_metric="AUC",
        early_stopping_rounds=early_stopping,
        cat_features=CATEGORICAL_FEATURES if categorical is None else categorical,  # native, no one-hot
        verbose=0,
        allow_writing_files=False,
    )


def make_logistic_baseline(params: dict[str, Any], seed: int, numeric: list[str] | None = None,
                           categorical: list[str] | None = None) -> Pipeline:
    numeric = NUMERIC_FEATURES if numeric is None else numeric
    categorical = CATEGORICAL_FEATURES if categorical is None else categorical
    pre = ColumnTransformer(
        [
            ("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                              ("scale", StandardScaler())]), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), categorical),
        ]
    )
    return Pipeline([("pre", pre), ("clf", LogisticRegression(**_regularisation(params), random_state=seed))])


def _regularisation(params: dict[str, Any]) -> dict[str, Any]:
    """scikit-learn >= 1.10 replaces C with alpha = 1 / C; accept the config's C on any version."""
    params = dict(params)
    if "C" in params and "alpha" in inspect.signature(LogisticRegression).parameters:
        params["alpha"] = 1.0 / params.pop("C")
    return params


@dataclass
class CreditRiskModel:
    estimator: Any
    threshold: float
    metadata: dict[str, Any] = field(default_factory=dict)
    features: list[str] | None = None  # None = all FEATURES (models saved before v1.1)

    @property
    def feature_names(self) -> list[str]:
        return getattr(self, "features", None) or FEATURES

    @property
    def view(self) -> str:
        """'investor' if the model uses Lending Club's grade / rate / listing, else 'lender'."""
        lc = {f for f, (stage, _) in FEATURE_SOURCE.items() if stage in ("lc_pricing", "lc_listing")}
        return "investor" if lc & set(self.feature_names) else "lender"

    @property
    def required_inputs(self) -> list[str]:
        return required_raw_columns(self.feature_names)

    def predict_proba(self, raw: pd.DataFrame) -> np.ndarray:
        """P(bad loan) for each row of raw Lending Club-style application data."""
        X = build_features(raw, self.feature_names)[self.feature_names]
        return self.estimator.predict_proba(X)[:, 1]

    def decide(self, raw: pd.DataFrame) -> pd.DataFrame:
        p = self.predict_proba(raw)
        return pd.DataFrame(
            {"prob_default": p, "decision": np.where(p >= self.threshold, "reject", "approve")},
            index=raw.index,
        )
