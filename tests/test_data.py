import pytest

from credit_risk.data import TARGET, make_target, parse_issue_date, time_split


def test_target_keeps_only_resolved_loans(raw_loans, config):
    df = make_target(raw_loans, config["target"]["bad_statuses"], config["target"]["good_statuses"])
    assert "Current" not in set(df["loan_status"])
    assert set(df[TARGET]) == {0, 1}
    assert (df.loc[df["loan_status"] == "Charged Off", TARGET] == 1).all()
    assert (df.loc[df["loan_status"] == "Fully Paid", TARGET] == 0).all()


def test_time_split_is_ordered_and_disjoint(raw_loans, config):
    df = make_target(raw_loans, config["target"]["bad_statuses"], config["target"]["good_statuses"])
    train, valid, test = time_split(df, "issue_d", **config["split"])
    d = {name: parse_issue_date(part["issue_d"]) for name, part in
         (("train", train), ("valid", valid), ("test", test))}
    assert d["train"].max() < d["valid"].min()
    assert d["valid"].max() < d["test"].min()
    assert len(train) + len(valid) + len(test) == len(df)
    assert not set(train.index) & set(test.index)


def test_empty_split_raises(raw_loans, config):
    df = make_target(raw_loans, config["target"]["bad_statuses"], config["target"]["good_statuses"])
    with pytest.raises(ValueError, match="empty"):
        time_split(df, "issue_d", train_end="2030-01-01", valid_end="2031-01-01")
