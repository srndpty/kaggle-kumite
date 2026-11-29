import json
from datetime import date, timedelta
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl
import prepare
import pytest
from features import (
    KEY,
    TEST,
    VALID,
    attach_labels,
    build_window,
    check_training_starts,
    training_starts,
)
from train import (
    add_recent_change,
    check_scores,
    nwrmsle,
    oof_scores,
    trial_of,
    validate_submission,
)

from kumite.provenance import file_sha256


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
    deleted = history.filter(pl.col("date") < origin)
    added = pl.concat(
        [
            deleted,
            history.tail(1).with_columns(
                pl.lit(origin).alias("date"), pl.lit(1000.0).alias("unit_sales")
            ),
        ]
    )
    assert original.equals(build_window(deleted, items, stores, origin))
    assert original.equals(build_window(added, items, stores, origin))
    assert "onpromotion" not in original.columns and "promo" not in original.columns
    assert "unit_sales" not in original.columns
    assert (
        attach_labels(added.pipe(build_window, items, stores, origin), added, origin)[
            "unit_sales"
        ].max()
        == 1000
    )
    assert original.height == 32
    first, missing = (
        attach_labels(original, history, origin).filter(pl.col("item_nbr") == 1).head(2).to_dicts()
    )
    assert first["unit_sales"] == missing["unit_sales"] == 0
    assert first["mean7"] == pytest.approx(np.log(8) / 7)
    assert first["mean28"] == pytest.approx((np.log(4) + np.log(8)) / 28)
    assert first["weight"] == 1.25 and first["promo_days"] == 1 and first["known_days"] == 2
    query = history.filter(pl.col("item_nbr") == 2, pl.col("date") >= origin).drop("unit_sales")
    cold = build_window(history, items, stores, origin, query).row(0, named=True)
    assert cold["history_rows"] == cold["mean28"] == 0
    assert len(training_starts(origin)) == 8
    assert training_starts(origin)[-1] == origin - timedelta(days=16)
    with pytest.raises(ValueError, match="学習ラベル"):
        check_training_starts(origin, (origin - timedelta(days=15),))
    with pytest.raises(ValueError):
        trial_of("E01-repro")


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


def test_cache_rejects_changed_inputs_and_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = {
        name: tmp_path / f"{name}.parquet"
        for name in ("history", "sample_submission", str(TEST), *map(str, prepare.STAMPS))
    }
    for path in paths.values():
        path.write_bytes(b"original")
    identity = {"prepare.py": "original"}
    monkeypatch.setattr(prepare, "inputs", lambda: identity.copy())
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {"inputs": identity, "cache": {name: file_sha256(path) for name, path in paths.items()}}
        ),
        encoding="utf-8",
    )
    prepare.verify_cache(tmp_path)
    identity["prepare.py"] = "changed"
    with pytest.raises(ValueError, match="前処理"):
        prepare.verify_cache(tmp_path)
    identity["prepare.py"] = "original"
    paths["history"].write_bytes(b"changed")
    with pytest.raises(ValueError, match="キャッシュ"):
        prepare.verify_cache(tmp_path)


def test_prepare_publishes_complete_generation_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(prepare, "CACHE", tmp_path)

    def build(path: Path) -> None:
        (path / "manifest.json").write_bytes(b"complete")

    monkeypatch.setattr(prepare, "prepare", build)
    prepare.main()
    pointer = tmp_path / "current"
    first = pointer.read_text().strip()
    prepare.main()
    second = pointer.read_text().strip()
    assert first != second
    assert (tmp_path / first / "manifest.json").read_bytes() == b"complete"

    def interrupted(path: Path) -> None:
        (path / "manifest.json").write_bytes(b"partial")
        raise RuntimeError("interrupted")

    monkeypatch.setattr(prepare, "prepare", interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        prepare.main()
    assert pointer.read_text().strip() == second
    assert (tmp_path / second / "manifest.json").read_bytes() == b"complete"


def test_oof_rejects_wrong_keys_or_order() -> None:
    frames = tuple(
        pl.DataFrame(
            {
                "date": [day, day],
                "store_nbr": [1, 1],
                "item_nbr": [1, 2],
                "unit_sales": [0.0, 1.0],
                "weight": [1.0, 1.0],
            }
        )
        for day in VALID
    )
    oof = pl.concat(
        [
            frame.select(
                pl.lit(day).alias("window"), *KEY, pl.col("unit_sales").alias("prediction")
            )
            for day, frame in zip(VALID, frames, strict=True)
        ]
    )
    assert oof_scores(frames, oof) == ([0.0, 0.0, 0.0], 0.0)
    for column in ("window", "date", "item_nbr"):
        changed = oof.with_columns(pl.col(column).shift(1, fill_value=oof[column][-1]))
        with pytest.raises(ValueError, match="OOF キー"):
            oof_scores(frames, changed)
    with pytest.raises(ValueError, match="OOF キー"):
        oof_scores(frames, oof.reverse())


def test_submission_zip_rejects_tampered_csv(tmp_path: Path) -> None:
    csv = tmp_path / "submission.csv"
    csv.write_text("id,unit_sales\n1,0.5\n", encoding="utf-8")
    sample = pl.Series("id", [1])
    with ZipFile(tmp_path / "submission.zip", "w") as archive:
        archive.write(csv, csv.name)
    validate_submission(tmp_path, sample)
    with ZipFile(tmp_path / "submission.zip", "w") as archive:
        archive.writestr(csv.name, "id,unit_sales\n1,0.6\n")
    with pytest.raises(ValueError, match="ZIP"):
        validate_submission(tmp_path, sample)
