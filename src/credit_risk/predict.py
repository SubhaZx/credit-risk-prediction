"""Batch scoring.

    python -m credit_risk.predict --input applications.csv --output scored.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from .model import CreditRiskModel

DEFAULT_MODEL = "models/model.joblib"


def load_model(path: str | Path = DEFAULT_MODEL) -> CreditRiskModel:
    model = joblib.load(path)
    if not isinstance(model, CreditRiskModel):
        raise TypeError(f"{path} does not contain a CreditRiskModel")
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()

    model = load_model(args.model)
    applications = pd.read_csv(args.input, low_memory=False)
    scored = pd.concat([applications, model.decide(applications)], axis=1)
    scored.to_csv(args.output, index=False)
    print(f"Scored {len(scored):,} rows -> {args.output} "
          f"(approve {int((scored['decision'] == 'approve').sum()):,})")


if __name__ == "__main__":
    main()
