from datetime import date

import numpy as np
import polars as pl
from features import DATE, EXPIRE, ID, RAW, TARGET, make_snapshot
from train import evaluation_for, logloss


def test_snapshot_cutoff_ties_and_missing_history() -> None:
    data = pl.DataFrame(
        [
            ("a", "20170101", "20170415", 1, 30, 50, 50, 0, 0),
            ("a", "20170302", "20170416", 1, 30, 20, 20, 1, 1),
            ("a", "20170302", "20170417", 1, 15, 30, 30, 0, 0),
            ("a", "20170401", "20170501", 1, 10, 999, 999, 1, 0),
        ],
        schema=list(RAW),
        orient="row",
    )
    users = pl.DataFrame({ID: ["b", "a"], TARGET: [0, 1]})
    cutoff = date(2017, 4, 1)
    first = make_snapshot(users, data.lazy(), cutoff)
    assert first[ID].to_list() == ["b", "a"]
    assert first["total_count"].to_list() == [None, 3]
    assert first["count_30"].to_list() == [None, 2]
    assert first["count_90"].to_list() == [None, 3]
    assert first["actual_amount_paid"].to_list() == [None, 30]
    assert first["expiry_change"].to_list() == [None, 1]
    assert first["auto_renew_change"].to_list() == [None, 1]
    assert first["days_since_cancel"].to_list() == [None, 30]
    newer = make_snapshot(
        users.with_columns((1 - pl.col(TARGET)).alias(TARGET)),
        data.with_columns(
            pl.when(pl.col(DATE) == "20170401")
            .then(pl.lit("20171001"))
            .otherwise(pl.col(EXPIRE))
            .alias(EXPIRE)
        ).lazy(),
        cutoff,
    )
    assert first.drop(TARGET).equals(newer.drop(TARGET))


def test_month_keeps_both_rows_for_same_member() -> None:
    first = pl.DataFrame({ID: ["same"], TARGET: [0]})
    second = pl.DataFrame({ID: ["same"], TARGET: [1]})
    labels, splits, _ = evaluation_for(first, second, "a")
    assert labels.tolist() == [0, 1]
    assert splits[0][0].tolist() == [0]
    assert splits[0][1].tolist() == [1]


def test_logloss_matches_manual_value() -> None:
    np.testing.assert_allclose(
        logloss(np.array([1, 0]), np.array([0.8, 0.3])), -np.log(0.8 * 0.7) / 2
    )
