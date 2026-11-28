import json
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import prepare as preparation
import pytest
from features import DATE, EXPIRE, ID, RAW, TARGET, make_snapshot
from train import COMP, evaluation_for, logloss, purpose

from kumite.experiments import ExperimentRecord
from kumite.provenance import file_sha256
from kumite.quality_gates import dense_oof


def test_reproduction_plan_preserves_final_configurations() -> None:
    final = json.loads((COMP / "selection-plan-final.json").read_text(encoding="utf-8"))
    repro = json.loads((COMP / "selection-plan-repro.json").read_text(encoding="utf-8"))
    assert repro["tolerance"] == final["tolerance"]
    assert [purpose(run_id) for run_id in repro["candidates"]] == [
        purpose(run_id) for run_id in final["candidates"]
    ]
    assert set(final["candidates"]).isdisjoint(repro["candidates"])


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


@pytest.fixture
def snapshot_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(preparation, "DATA", tmp_path)
    monkeypatch.setattr(preparation, "CACHE", tmp_path)
    monkeypatch.setattr(preparation, "TABLES", ("input.csv",))
    (tmp_path / "input.csv").write_text("source", encoding="utf-8")
    hashes = {}
    for name in ("feb", "mar", "apr"):
        file = tmp_path / f"{name}.parquet"
        pl.DataFrame({ID: ["a"], TARGET: [0]}).write_parquet(file)
        hashes[name] = file_sha256(file)
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "inputs": preparation.source_hash(),
                "features": preparation.feature_hash(),
                "parquet": hashes,
            }
        ),
        encoding="utf-8",
    )
    return tmp_path


@pytest.mark.parametrize("change", ["source", "code", "parquet", "missing", "partial"])
def test_snapshot_cache_rejects_incomplete_or_changed_inputs(
    snapshot_cache: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    root = snapshot_cache
    preparation.load_snapshots("feb", "mar")
    if change == "source":
        (root / "input.csv").write_text("different", encoding="utf-8")
    elif change == "code":
        monkeypatch.setattr(preparation, "feature_hash", lambda: "different")
    elif change == "parquet":
        (root / "feb.parquet").write_bytes(b"broken parquet")
    elif change == "missing":
        (root / "manifest.json").unlink()
    else:
        pl.DataFrame({ID: ["a"], TARGET: [0], "changed": [1]}).write_parquet(root / "mar.parquet")
    with pytest.raises((ValueError, FileNotFoundError)):
        preparation.load_snapshots("feb", "mar")


def test_cv_identity_rejects_changed_feature_rules(
    snapshot_cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (feb, mar), previous = preparation.load_snapshots("feb", "mar")
    marker = snapshot_cache / "manifest.json"
    raw = json.loads(marker.read_text(encoding="utf-8"))
    raw["features"] = "new feature rules"
    monkeypatch.setattr(preparation, "feature_hash", lambda: "new feature rules")
    marker.write_text(json.dumps(raw), encoding="utf-8")
    _, current = preparation.load_snapshots("feb", "mar")
    labels, splits, _ = evaluation_for(feb, mar, current)
    assess = dense_oof(labels, splits, logloss, expected_shape=labels.shape, data_hash=current)
    record = ExperimentRecord(
        competition_id="036",
        run_id="old",
        metric="LogLoss",
        data_hash=previous,
        greater_is_better=False,
        data_version="v1",
        split_version="v1",
        split_hash="",
        seed=42,
        hypothesis="",
        changed_one_thing="",
        model="",
        fold_scores=[],
        oof_score=0.0,
        code_version="old",
    )

    def unexpected_read(name: str) -> Path:
        raise AssertionError(name)

    with pytest.raises(ValueError, match="評価データ"):
        assess(unexpected_read, record)


def test_new_transactions_merge_only_for_april() -> None:
    rows = [("a", "20170201", "20170401", 1, 30, price, price, 0, 0) for price in (10, 20, 30)]
    first, second, new = rows
    old = pl.DataFrame([first, second, second], schema=list(RAW), orient="row").lazy()
    update = pl.DataFrame([first, first, second, new, new], schema=list(RAW), orient="row").lazy()
    for month in ("feb", "mar"):
        assert preparation.history_for(month, old, update).collect().rows() == [
            first,
            second,
            second,
        ]
    assert preparation.history_for("apr", old, update).collect().rows() == [
        first,
        second,
        second,
        new,
        new,
    ]
