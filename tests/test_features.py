import numpy as np
import pandas as pd
import pytest

from credit_risk.features import (
    ALLOWED_RAW_COLUMNS,
    FEATURES,
    LEAKAGE_COLUMNS,
    build_features,
    parse_earliest_cr_line,
    parse_emp_length,
)


def test_allow_list_contains_no_post_origination_columns():
    assert not set(ALLOWED_RAW_COLUMNS) & set(LEAKAGE_COLUMNS)
    assert not set(FEATURES) & set(LEAKAGE_COLUMNS)


def test_leaky_input_columns_cannot_change_features(raw_loans):
    """Scrambling every post-origination column must not change a single feature value."""
    scrambled = raw_loans.copy()
    for col in LEAKAGE_COLUMNS:
        if col in scrambled:
            scrambled[col] = np.random.default_rng(1).permutation(scrambled[col].to_numpy())
    pd.testing.assert_frame_equal(build_features(raw_loans), build_features(scrambled))


def test_output_has_exactly_the_feature_columns(raw_loans):
    out = build_features(raw_loans)
    assert list(out.columns) == FEATURES
    assert len(out) == len(raw_loans)


def test_missing_required_column_is_an_error(raw_loans):
    with pytest.raises(KeyError):
        build_features(raw_loans.drop(columns=["int_rate"]))


def test_emp_length_parsing():
    s = pd.Series(["10+ years", "< 1 year", "1 year", "3 years", None])
    assert parse_emp_length(s).tolist()[:4] == [10, 0, 1, 3]
    assert np.isnan(parse_emp_length(s).iloc[4])


def test_two_digit_credit_line_year_is_never_after_issue_date():
    issue = pd.to_datetime(pd.Series(["2012-06-01", "2012-06-01"]))
    parsed = parse_earliest_cr_line(pd.Series(["Jan-65", "Mar-04"]), issue)
    assert parsed.iloc[0].year == 1965
    assert parsed.iloc[1].year == 2004


def test_sub_grade_mapping_is_fixed():
    row = pd.DataFrame({c: [1.0] for c in ALLOWED_RAW_COLUMNS})
    row["term"], row["emp_length"] = " 36 months", "2 years"
    row["issue_d"], row["earliest_cr_line"] = "Jan-12", "Jan-02"
    for col in ["home_ownership", "verification_status", "purpose", "initial_list_status"]:
        row[col] = "x"
    for grade, sub, expected in [("A", "A1", 0), ("C", "C2", 11), ("G", "G5", 34)]:
        row["grade"], row["sub_grade"] = grade, sub
        assert build_features(row)["sub_grade_num"].iloc[0] == expected


def test_ratios_handle_zero_income():
    from credit_risk.synthetic import make_synthetic_loans

    df = make_synthetic_loans(5)
    df.loc[0, "annual_inc"] = 0
    out = build_features(df)
    assert np.isnan(out.loc[0, "loan_to_income"])
    assert np.isfinite(out["loan_to_income"].dropna()).all()
