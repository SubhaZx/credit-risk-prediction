"""Data-quality checks written next to the metrics on every training run."""

from __future__ import annotations

import pandas as pd

from .data import parse_issue_date

# Bureau fields that Lending Club only started reporting part-way through 2007-2014.
LATE_REPORTED = ["tot_coll_amt", "tot_cur_bal", "total_rev_hi_lim"]


def missing_by_split(frames: dict[str, pd.DataFrame], min_share: float = 0.0) -> pd.DataFrame:
    """Share of missing values per feature in each split (rows: features, columns: splits)."""
    out = pd.DataFrame({name: df.isna().mean() for name, df in frames.items()})
    out = out[(out > min_share).any(axis=1)]
    return out.sort_values(next(iter(frames)), ascending=False).round(4)


def missing_by_period(df: pd.DataFrame, columns: list[str], date_col: str, freq: str = "Q") -> pd.DataFrame:
    """Share of missing values per issue period for the given raw columns."""
    period = parse_issue_date(df[date_col]).dt.to_period(freq).astype(str)
    cols = [c for c in columns if c in df.columns]
    table = df[cols].isna().groupby(period).mean()
    table.insert(0, "loans", period.value_counts().reindex(table.index))
    table.index.name = "issue_period"
    return table.round(4)


def first_reported_period(by_period: pd.DataFrame, column: str, max_missing: float = 0.5) -> str | None:
    """First issue period in which less than max_missing of the column is missing."""
    ok = by_period.index[by_period[column] < max_missing]
    return str(ok[0]) if len(ok) else None
