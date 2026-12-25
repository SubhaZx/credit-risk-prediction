"""Feature engineering with an explicit allow-list of origination-time columns.

Rule: a feature may only use information that exists on the day the loan
application is decided. Anything recorded after the loan was issued (payments,
recoveries, late fees, last credit pull date ...) leaks the outcome into the
model and makes offline metrics look better than they will be in production.

Using an allow-list (not a block-list) means a new column in the raw data can
never sneak into the model by accident.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Raw columns known at application time. These are the ONLY raw inputs used.
RAW_NUMERIC = [
    "loan_amnt",
    "int_rate",
    "installment",
    "annual_inc",
    "dti",
    "delinq_2yrs",
    "inq_last_6mths",
    "mths_since_last_delinq",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "acc_now_delinq",
    "collections_12_mths_ex_med",
    "tot_coll_amt",
    "tot_cur_bal",
    "total_rev_hi_lim",
]
RAW_CATEGORICAL = [
    "home_ownership",
    "verification_status",
    "purpose",
    "initial_list_status",
]
RAW_OTHER = ["term", "emp_length", "grade", "sub_grade", "issue_d", "earliest_cr_line"]
ALLOWED_RAW_COLUMNS = RAW_NUMERIC + RAW_CATEGORICAL + RAW_OTHER

# Columns that are only known AFTER the loan is issued. Never use them as features.
# (They are still useful for evaluating business impact, see evaluate.py.)
LEAKAGE_COLUMNS = [
    "loan_status",
    "out_prncp",
    "out_prncp_inv",
    "total_pymnt",
    "total_pymnt_inv",
    "total_rec_prncp",
    "total_rec_int",
    "total_rec_late_fee",
    "recoveries",
    "collection_recovery_fee",
    "last_pymnt_d",
    "last_pymnt_amnt",
    "next_pymnt_d",
    "last_credit_pull_d",
    "pymnt_plan",
]

ENGINEERED_NUMERIC = [
    "term_months",
    "emp_length_years",
    "credit_history_years",
    "grade_num",
    "sub_grade_num",
    "loan_to_income",
    "installment_to_monthly_income",
    "total_balance_to_income",
    "revol_bal_to_limit",
    "delinquency_rate",
    "accounts_per_credit_year",
    "term_x_int_rate",
]

NUMERIC_FEATURES = RAW_NUMERIC + ENGINEERED_NUMERIC
CATEGORICAL_FEATURES = RAW_CATEGORICAL
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# When is each feature known? Stages of a Lending Club application, in time order:
#   application  - typed in by the borrower on the application form
#   bureau       - read from the credit report pulled when the application is received
#   underwriting - computed or checked by Lending Club while underwriting (DTI, income check)
#   lc_pricing   - OUTPUT of Lending Club's own risk model: grade, sub-grade, interest rate
#                  and everything derived from the rate (installment)
#   lc_listing   - how Lending Club listed the loan to investors (whole vs fractional)
# All stages happen before the loan is funded, so all are allowed for an investor deciding
# whether to fund a listed loan. A lender scoring a raw application would not yet have
# lc_pricing / lc_listing: train with `features.exclude_stages` to simulate that view.
STAGES = ["application", "bureau", "underwriting", "lc_pricing", "lc_listing"]
FEATURE_SOURCE: dict[str, tuple[str, str]] = {
    # feature: (stage, how it is obtained)
    "loan_amnt": ("application", "amount requested by the borrower"),
    "annual_inc": ("application", "self-reported annual income"),
    "emp_length_years": ("application", "from emp_length ('10+ years' -> 10)"),
    "home_ownership": ("application", "RENT / OWN / MORTGAGE / OTHER"),
    "purpose": ("application", "loan purpose chosen by the borrower"),
    "term_months": ("application", "36 or 60 months, chosen by the borrower"),
    "loan_to_income": ("application", "loan_amnt / annual_inc"),
    "delinq_2yrs": ("bureau", "30+ day delinquencies in the last 2 years"),
    "inq_last_6mths": ("bureau", "credit inquiries in the last 6 months"),
    "mths_since_last_delinq": ("bureau", "months since last delinquency (missing = never)"),
    "open_acc": ("bureau", "open credit lines"),
    "pub_rec": ("bureau", "derogatory public records"),
    "revol_bal": ("bureau", "revolving balance"),
    "revol_util": ("bureau", "revolving utilisation, %"),
    "total_acc": ("bureau", "total credit lines ever"),
    "acc_now_delinq": ("bureau", "accounts currently delinquent"),
    "collections_12_mths_ex_med": ("bureau", "collections in last 12 months, excl. medical"),
    "tot_coll_amt": ("bureau", "total collection amounts ever owed; not reported for older loans"),
    "tot_cur_bal": ("bureau", "total current balance of all accounts; not reported for older loans"),
    "total_rev_hi_lim": ("bureau", "total revolving credit limit; not reported for older loans"),
    "credit_history_years": ("bureau", "issue date - earliest_cr_line"),
    "total_balance_to_income": ("bureau", "tot_cur_bal / annual_inc"),
    "revol_bal_to_limit": ("bureau", "revol_bal / total_rev_hi_lim"),
    "delinquency_rate": ("bureau", "delinq_2yrs / total_acc"),
    "accounts_per_credit_year": ("bureau", "total_acc / credit_history_years"),
    "dti": ("underwriting", "monthly debt payments / monthly income, computed by Lending Club"),
    "verification_status": ("underwriting", "whether Lending Club verified the income"),
    "int_rate": ("lc_pricing", "interest rate set by Lending Club from its risk grade"),
    "grade_num": ("lc_pricing", "Lending Club risk grade A-G as 0-6"),
    "sub_grade_num": ("lc_pricing", "Lending Club sub-grade A1-G5 as 0-34"),
    "installment": ("lc_pricing", "monthly payment, computed from amount, term and int_rate"),
    "installment_to_monthly_income": ("lc_pricing", "installment / (annual_inc / 12)"),
    "term_x_int_rate": ("lc_pricing", "term_months * int_rate"),
    "initial_list_status": ("lc_listing", "w = whole loan, f = fractional listing"),
}


def select_features(exclude_stages: list[str] | tuple[str, ...] = (),
                    exclude: list[str] | tuple[str, ...] = ()) -> tuple[list[str], list[str]]:
    """(numeric, categorical) features to train on, after dropping stages / named features."""
    unknown = [st for st in exclude_stages if st not in STAGES]
    if unknown:
        raise ValueError(f"Unknown stages {unknown}; choose from {STAGES}")
    drop = set(exclude) | {f for f, (st, _) in FEATURE_SOURCE.items() if st in exclude_stages}
    unknown_feats = sorted(set(exclude) - set(FEATURES))
    if unknown_feats:
        raise ValueError(f"Unknown features {unknown_feats}")
    return ([f for f in NUMERIC_FEATURES if f not in drop],
            [f for f in CATEGORICAL_FEATURES if f not in drop])


def feature_table_markdown() -> str:
    """Markdown table of every feature, its stage and source (used for docs/FEATURES.md)."""
    rows = ["| Feature | Stage | Source |", "|---|---|---|"]
    order = {st: i for i, st in enumerate(STAGES)}
    for f, (st, how) in sorted(FEATURE_SOURCE.items(), key=lambda kv: (order[kv[1][0]], FEATURES.index(kv[0]))):
        rows.append(f"| `{f}` | {st} | {how} |")
    return "\n".join(rows)

GRADES = "ABCDEFG"


def _to_number(s: pd.Series) -> pd.Series:
    """'13.5%' -> 13.5, ' 36 months' -> 36."""
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    return pd.to_numeric(s.astype(str).str.extract(r"(-?\d+\.?\d*)")[0], errors="coerce")


def parse_emp_length(s: pd.Series) -> pd.Series:
    """'10+ years' -> 10, '< 1 year' -> 0, '3 years' -> 3, missing -> NaN."""
    text = s.astype("string")
    years = pd.to_numeric(text.str.extract(r"(\d+)")[0], errors="coerce")
    return years.where(~text.str.contains("<", na=False), 0.0).astype(float)


def parse_earliest_cr_line(cr_line: pd.Series, issue_date: pd.Series) -> pd.Series:
    """Parse 'Jan-65'. Two-digit years can land in the future (2065): move those back 100 years."""
    dt = pd.to_datetime(cr_line, format="%b-%y", errors="coerce")
    in_future = dt > issue_date
    dt = dt.where(~in_future, dt - pd.DateOffset(years=100))
    return dt


def _safe_ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    return (num / den.where(den != 0)).replace([np.inf, -np.inf], np.nan)


# Raw columns that only feed Lending Club pricing / listing features. A model trained without
# those features (lender view) does not need them, so they may be absent at scoring time.
PRICING_RAW_COLUMNS: dict[str, list[str]] = {
    "int_rate": ["int_rate", "term_x_int_rate"],
    "installment": ["installment", "installment_to_monthly_income"],
    "grade": ["grade_num"],
    "sub_grade": ["sub_grade_num"],
    "initial_list_status": ["initial_list_status"],
}


def required_raw_columns(features: list[str] | None = None) -> list[str]:
    """Raw input columns needed to compute the given features (default: all FEATURES)."""
    features = FEATURES if features is None else features
    optional = {raw for raw, feats in PRICING_RAW_COLUMNS.items() if not set(feats) & set(features)}
    return [c for c in ALLOWED_RAW_COLUMNS if c not in optional]


def build_features(df: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
    """Return a frame with exactly FEATURES as columns. Input may contain any extra columns.

    `features` (the model's own list) only relaxes which raw columns must be present: a
    lender-view model can score applications that have no Lending Club grade or rate.
    """
    missing = [c for c in required_raw_columns(features) if c not in df.columns]
    if missing:
        raise KeyError(f"Input is missing required columns: {missing}")

    df = df.reindex(columns=list(df.columns) + [c for c in ALLOWED_RAW_COLUMNS if c not in df.columns])
    raw = df[ALLOWED_RAW_COLUMNS].copy()  # allow-list: nothing else gets through
    out = pd.DataFrame(index=raw.index)

    for col in RAW_NUMERIC:
        out[col] = _to_number(raw[col])
    for col in RAW_CATEGORICAL:
        out[col] = raw[col].astype("string").fillna("missing").astype(object)

    issue_dt = pd.to_datetime(raw["issue_d"], format="%b-%y", errors="coerce")
    cr_line_dt = parse_earliest_cr_line(raw["earliest_cr_line"], issue_dt)

    out["term_months"] = _to_number(raw["term"])
    out["emp_length_years"] = parse_emp_length(raw["emp_length"])
    out["credit_history_years"] = (issue_dt - cr_line_dt).dt.days / 365.25
    out["grade_num"] = raw["grade"].map({g: i for i, g in enumerate(GRADES)}).astype(float)
    # A1 -> 0 ... G5 -> 34 (fixed mapping, does not depend on which values appear in the data)
    sub = raw["sub_grade"].astype("string")
    out["sub_grade_num"] = (
        sub.str[0].map({g: i for i, g in enumerate(GRADES)}).astype(float) * 5
        + pd.to_numeric(sub.str[1], errors="coerce")
        - 1
    )

    out["loan_to_income"] = _safe_ratio(out["loan_amnt"], out["annual_inc"])
    out["installment_to_monthly_income"] = _safe_ratio(out["installment"], out["annual_inc"] / 12)
    out["total_balance_to_income"] = _safe_ratio(out["tot_cur_bal"], out["annual_inc"])
    out["revol_bal_to_limit"] = _safe_ratio(out["revol_bal"], out["total_rev_hi_lim"])
    out["delinquency_rate"] = _safe_ratio(out["delinq_2yrs"], out["total_acc"])
    out["accounts_per_credit_year"] = _safe_ratio(out["total_acc"], out["credit_history_years"])
    out["term_x_int_rate"] = out["term_months"] * out["int_rate"]

    return out[FEATURES]
