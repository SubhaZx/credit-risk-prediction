"""Loading raw data, building the target and the out-of-time split."""

from __future__ import annotations

import pandas as pd

TARGET = "credit_risk"  # 1 = bad loan (default / charged off), 0 = good loan


def load_raw(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    return df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])


def parse_issue_date(s: pd.Series) -> pd.Series:
    """Lending Club dates look like 'Dec-11'."""
    return pd.to_datetime(s, format="%b-%y", errors="coerce")


def make_target(df: pd.DataFrame, bad_statuses: list[str], good_statuses: list[str]) -> pd.DataFrame:
    """Keep only loans with a final outcome and add the binary target.

    Loans that are still running (Current, In Grace Period, Late ...) are dropped:
    their outcome is unknown, so labelling them 'good' would bias the model.
    """
    resolved = df[df["loan_status"].isin(bad_statuses + good_statuses)].copy()
    resolved[TARGET] = resolved["loan_status"].isin(bad_statuses).astype(int)
    return resolved


def time_split(
    df: pd.DataFrame, date_col: str, train_end: str, valid_end: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split by issue date: train <= train_end < valid <= valid_end < test."""
    dates = parse_issue_date(df[date_col])
    if dates.isna().any():
        raise ValueError(f"{int(dates.isna().sum())} rows have an unparseable '{date_col}'")
    train_end_ts, valid_end_ts = pd.Timestamp(train_end), pd.Timestamp(valid_end)
    train = df[dates <= train_end_ts]
    valid = df[(dates > train_end_ts) & (dates <= valid_end_ts)]
    test = df[dates > valid_end_ts]
    for name, part in (("train", train), ("valid", valid), ("test", test)):
        if part.empty:
            raise ValueError(f"The {name} split is empty: check split dates in the config")
    return train, valid, test
