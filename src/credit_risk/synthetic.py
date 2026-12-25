"""Small fake dataset with the Lending Club column layout.

Used by the tests and by `make demo`, so the whole pipeline can run without
downloading the real data. Numbers it produces mean nothing: never report them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_synthetic_loans(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    grades = rng.choice(list("ABCDEFG"), size=n, p=[0.17, 0.29, 0.26, 0.16, 0.08, 0.03, 0.01])
    grade_idx = np.array(["ABCDEFG".index(g) for g in grades])
    int_rate = 6 + grade_idx * 3.2 + rng.normal(0, 1, n)
    loan_amnt = rng.integers(10, 350, n) * 100.0
    term = rng.choice([" 36 months", " 60 months"], size=n, p=[0.75, 0.25])
    months = np.where(term == " 36 months", 36, 60)
    r = int_rate / 1200
    installment = loan_amnt * r / (1 - (1 + r) ** -months)
    annual_inc = np.exp(rng.normal(11, 0.5, n))
    dti = rng.uniform(0, 35, n)

    logit = -3.2 + 0.35 * grade_idx + 0.02 * dti + 0.4 * (months == 60) + rng.normal(0, 0.8, n)
    bad = rng.random(n) < 1 / (1 + np.exp(-logit))
    status = np.where(bad, "Charged Off", "Fully Paid")
    status[rng.random(n) < 0.08] = "Current"  # unresolved loans, must be filtered out

    months_idx = rng.integers(0, 12 * 6, n)  # Jan-2009 .. Dec-2014
    issue = pd.to_datetime("2009-01-01") + pd.to_timedelta(months_idx * 30.44, unit="D")
    issue_d = issue.strftime("%b-%y")
    cr_years = rng.integers(2, 35, n)
    earliest = (issue - pd.to_timedelta(cr_years * 365.25, unit="D")).strftime("%b-%y")

    total_pymnt = np.where(bad, loan_amnt * rng.uniform(0.1, 0.8, n), installment * months)
    # Like the real extract: these bureau totals are only reported for loans issued from mid-2012.
    not_reported = issue < pd.Timestamp("2012-07-01")

    return pd.DataFrame({
        "id": np.arange(n),
        "loan_amnt": loan_amnt,
        "funded_amnt": loan_amnt,
        "term": term,
        "int_rate": int_rate.round(2),
        "installment": installment.round(2),
        "grade": grades,
        "sub_grade": [f"{g}{k}" for g, k in zip(grades, rng.integers(1, 6, n))],
        "emp_length": rng.choice(["< 1 year", "1 year", "5 years", "10+ years", None], size=n),
        "home_ownership": rng.choice(["RENT", "MORTGAGE", "OWN"], size=n),
        "annual_inc": annual_inc.round(0),
        "verification_status": rng.choice(["Verified", "Not Verified", "Source Verified"], size=n),
        "issue_d": issue_d,
        "loan_status": status,
        "purpose": rng.choice(["debt_consolidation", "credit_card", "home_improvement", "other"], size=n),
        "dti": dti.round(2),
        "delinq_2yrs": rng.poisson(0.2, n).astype(float),
        "earliest_cr_line": earliest,
        "inq_last_6mths": rng.poisson(0.8, n).astype(float),
        "mths_since_last_delinq": np.where(rng.random(n) < 0.5, np.nan, rng.integers(1, 80, n)),
        "open_acc": rng.integers(2, 30, n).astype(float),
        "pub_rec": rng.poisson(0.1, n).astype(float),
        "revol_bal": rng.integers(0, 40000, n).astype(float),
        "revol_util": rng.uniform(0, 100, n).round(1),
        "total_acc": rng.integers(5, 60, n).astype(float),
        "initial_list_status": rng.choice(["f", "w"], size=n),
        "acc_now_delinq": np.zeros(n),
        "collections_12_mths_ex_med": np.zeros(n),
        "tot_coll_amt": np.where(not_reported, np.nan, 0.0),
        "tot_cur_bal": np.where(not_reported, np.nan, rng.integers(1000, 300000, n)),
        "total_rev_hi_lim": np.where(not_reported, np.nan, rng.integers(5000, 80000, n)),
        # post-origination columns (leakage if used as features)
        "total_pymnt": total_pymnt.round(2),
        "recoveries": np.where(bad, loan_amnt * 0.05, 0.0),
        "last_pymnt_d": issue_d,
        "last_credit_pull_d": np.where(bad, "Jan-13", "Jan-16"),
        "total_rec_late_fee": np.where(bad, 15.0, 0.0),
    })


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Write a synthetic Lending Club-style CSV")
    parser.add_argument("--output", default="data/raw/synthetic_loans.csv")
    parser.add_argument("--n", type=int, default=5000)
    args = parser.parse_args()
    make_synthetic_loans(args.n).to_csv(args.output, index=False)
    print(f"wrote {args.n} synthetic rows to {args.output}")


if __name__ == "__main__":
    main()
