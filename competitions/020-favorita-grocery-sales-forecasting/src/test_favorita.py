from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from features import BASE, BLOCKS, build_window, training_starts
from train import add_recent_change, check_scores, nwrmsle


def test_origin_and_missing_values() -> None:
    origin = date(2017, 6, 29)
    offsets = [-91, -90, -28, -7, -1, 0, 1, 16]
    history = pl.DataFrame(
        {
            "date": [origin + timedelta(days=offset) for offset in offsets],
            "store_nbr": [1] * 8,
            "item_nbr": [2, 3, 1, 1, 1, 1, 2, 1],
            "unit_sales": [3.0, 1.0, 3.0, 7.0, -3.0, -10.0, 8.0, 90.0],
            "onpromotion": [True, True, True, False, None, False, True, True],
        }
    )
    items = pl.DataFrame(
        {
            "item_nbr": [1, 2, 3],
            "family": ["a", "b", "c"],
            "class": [1, 2, 3],
            "perishable": [1, 0, 0],
        }
    )
    stores = pl.DataFrame({"store_nbr": [1], "cluster": [1]})
    original = build_window(history, items, stores, origin)
    changed = history.with_columns(
        pl.when(pl.col("date") >= origin)
        .then(1000.0)
        .otherwise(pl.col("unit_sales"))
        .alias("unit_sales")
    )
    rebuilt = build_window(changed, items, stores, origin)
    features = list(dict.fromkeys((*BASE, *(n for block in BLOCKS.values() for n in block))))
    assert original.select("date", *features).equals(rebuilt.select("date", *features))
    assert original.height == 32
    first, missing = original.filter(pl.col("item_nbr") == 1).head(2).to_dicts()
    assert first["promo"] == 0 and missing["promo"] == 2
    assert first["unit_sales"] == missing["unit_sales"] == 0
    assert first["mean7"] == pytest.approx(np.log(8) / 7)
    assert first["mean28"] == pytest.approx((np.log(4) + np.log(8)) / 28)
    assert first["weight"] == 1.25 and first["promo_days"] == 1 and first["known_days"] == 2
    query = history.filter(pl.col("item_nbr") == 2, pl.col("date") >= origin).drop("unit_sales")
    cold = build_window(history, items, stores, origin, query).row(0, named=True)
    assert cold["history_rows"] == cold["mean28"] == 0
    assert len(training_starts(origin)) == 8
    assert training_starts(origin)[-1] == origin - timedelta(days=16)


def test_metric_and_invalid_predictions() -> None:
    actual = np.array([-2, 3])
    pred = np.array([0.0, 1.0])
    weights = np.array([1.0, 1.25])
    assert nwrmsle(actual, pred, weights) == pytest.approx(np.log(2) * np.sqrt(1.25 / 2.25))
    for invalid in (np.array([np.nan]), np.array([-1.0]), np.array([0.0, 1.0])):
        with pytest.raises(ValueError):
            check_scores(invalid, 1)


def test_recent_change_uses_disjoint_periods() -> None:
    frame = pl.DataFrame({"mean7": [8.0], "mean28": [5.0]})
    assert add_recent_change(frame)["recent_change"].item() == pytest.approx(4.0)
