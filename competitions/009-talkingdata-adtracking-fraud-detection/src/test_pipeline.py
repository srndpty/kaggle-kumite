"""厳密な過去限定特徴と最終提出の回帰テスト。"""

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from experiment import fit, matrix, predict, probabilities, validate_features
from prepare import BASE, DAY, history, label_rows, prepare, sample_fit

from kumite.provenance import file_sha256


def test_prepare_creates_missing_output_parent(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    output = tmp_path / "outputs" / "prepared"
    with pytest.raises(FileNotFoundError, match=r"train\.csv"):
        prepare(raw, output)
    assert output.parent.is_dir()
    assert not output.exists()
    assert list(output.parent.iterdir()) == []


def test_history_same_second_and_future_changes() -> None:
    rows = pl.DataFrame(
        {
            "row": [1, 2, 3, 4, 5, 6],
            "ip": [1, 1, 1, 1, 1, 2],
            "app": [1, 2, 1, 1, 1, 1],
            "t": [0, 0, 1, 3600, 3601, 0],
        }
    )
    observed = history(rows).sort("row")
    assert observed["ip_count"].to_list() == [0, 0, 2, 3, 4, 0]
    assert observed["ip_app_count"].to_list() == [0, 0, 1, 2, 3, 0]
    assert observed["ip_hour"].to_list() == [0, 0, 2, 3, 2, 0]
    assert observed["gap"].to_list() == [None, None, 1, 3599, 1, None]
    early = rows.filter(pl.col("t") <= 1)
    assert history(early).sort("row").equals(observed.filter(pl.col("t") <= 1))
    labels = rows.with_columns(pl.lit(1).alias("is_attributed"))
    assert history(labels).drop("is_attributed").sort("row").equals(observed)


def test_maturity_boundary_and_probabilities() -> None:
    labels = pl.DataFrame({"row": [0, 1, 2], "t": [3, 4, 5], "target": [0, 1, 1]})
    assert sample_fit(labels, DAY + 4)["row"].to_list() == [0, 1]
    with pytest.raises(ValueError, match="Invalid probability"):
        probabilities(np.array([np.nan, 1.2]), 2)


def test_quality_gate_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import experiment

    output = tmp_path / "outputs"
    prepared = output / "prepared"
    prepared.mkdir(parents=True)
    (tmp_path / "quality-gates.toml").write_text("version = 2")
    train = pl.DataFrame({"row": [0, 1, 2, 3], "target": [0, 1, 0, 1], "weight": [1.0] * 4})
    for k, offset in enumerate((0, 4, 8)):
        train.write_parquet(prepared / f"fit-{k}.parquet")
        pl.DataFrame(
            {"row": [offset + 12, offset + 13], "official": [0, 1], "target": [0, 1]}
        ).write_parquet(prepared / f"valid-{k}.parquet")
    train.write_parquet(prepared / "fit-test.parquet")
    pl.DataFrame({"row": [22, 23], "click_id": [9, 2]}).write_parquet(prepared / "test-ids.parquet")
    pl.DataFrame({"click_id": [2, 9]}).write_parquet(prepared / "sample.parquet")
    pl.DataFrame(
        {"row": list(range(24)), **{name: np.arange(24) % 2 for name in experiment.COLUMNS}}
    ).with_columns(
        pl.when(pl.col("ip_count") == 0).then(None).otherwise(1).alias("gap")
    ).write_parquet(prepared / "features-0.parquet")
    manifest = {
        "official": {},
        "generator": file_sha256(Path(__file__).with_name("prepare.py")),
        "polars": pl.__version__,
        "files": {p.name: file_sha256(p) for p in prepared.glob("*.parquet")},
    }
    (prepared / "manifest.json").write_text(json.dumps(manifest))
    p4 = tmp_path / "selection.toml"
    p4.write_text('candidates = ["E00"]\n[variants]\nE00 = "E00"\n')
    p6 = tmp_path / "selection-p6.toml"
    p6.write_text(
        'candidates = ["S00", "S01"]\nparent = "E00"\n[variants]\nS00 = "E00"\nS01 = "E00+hour"\n'
    )
    monkeypatch.setattr(experiment, "COMP", tmp_path)
    monkeypatch.setattr(experiment, "OUTPUT", output)
    monkeypatch.setattr(experiment, "P4", p4)
    monkeypatch.setattr(experiment, "P6", p6)

    def call(action: str, stage: str, run_id: str | None = None) -> None:
        args = ["experiment", action, "--raw", str(tmp_path), "--stage", stage]
        if run_id:
            args.extend(["--run", run_id])
        monkeypatch.setattr(sys, "argv", args)
        experiment.main()

    call("cv", "p4", "E00")
    call("select", "p4")
    call("cv", "p6", "S00")
    call("cv", "p6", "S01")
    call("select", "p6")
    call("export", "p6", "F00")
    export = output / "exports/outputs/runs/F00"
    assert pl.read_csv(export / "submission.csv")["click_id"].to_list() == [2, 9]
    receipt = output / "selection-p6.json"
    holdout = experiment.read_prepared(prepared, tmp_path).join(
        pl.read_parquet(prepared / "valid-2.parquet")
    )
    digest = file_sha256(receipt)
    experiment.verify_holdout(export, holdout, digest)
    with pytest.raises(ValueError, match="holdout evidence"):
        experiment.verify_holdout(export, holdout.reverse(), digest)
    with pytest.raises(ValueError, match="holdout evidence"):
        experiment.verify_holdout(export, holdout, "changed")
    np.save(export / "holdout.npy", np.array([np.nan, 0.4]))
    with pytest.raises(ValueError, match="Invalid probability"):
        experiment.verify_holdout(export, holdout, digest)
    with (prepared / "features-0.parquet").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="fingerprint"):
        call("select", "p6")


@pytest.mark.parametrize(
    ("column", "value"),
    [("app", None), ("ip_app_count", 2), ("ip_hour", -1), ("gap", None), ("gap", 0)],
)
def test_invalid_cached_features(column: str, value: int | None) -> None:
    from experiment import COLUMNS

    frame = pl.DataFrame({name: [1, 1] for name in COLUMNS})
    validate_features(frame)
    with pytest.raises(ValueError, match="feature"):
        validate_features(frame.with_columns(pl.lit(value, dtype=pl.Int64).alias(column)))


def test_capped_negative_sampling(monkeypatch: pytest.MonkeyPatch) -> None:
    import prepare

    monkeypatch.setattr(prepare, "CAP", 3)
    labels = pl.DataFrame({"row": list(range(10)), "t": [1] * 10, "target": [1, 1] + [0] * 8})
    chosen = sample_fit(labels, DAY + 1)
    assert chosen.equals(sample_fit(labels.reverse(), DAY + 1))
    assert chosen.filter(pl.col("target") == 1)["row"].to_list() == [0, 1]
    negative = chosen.filter(pl.col("target") == 0)
    assert negative.height == 3
    assert negative["weight"].sum() == pytest.approx(8.0)


def test_changed_validation_attribution_keeps_real_fit_and_prediction() -> None:
    from datetime import datetime, timedelta

    zero = datetime(2017, 11, 6)
    second = int(np.datetime64(zero, "s").astype(np.int64))
    cut = second + DAY + 2000
    rows = np.arange(404)
    ts = np.where(rows < 400, second + rows, cut + rows)
    frame = pl.DataFrame(
        {
            "row": rows,
            "t": ts,
            "ip": rows % 4,
            **{name: (rows % 2) + 1 for name in BASE},
            "is_attributed": (rows % 2).astype(np.uint8),
            "attributed_time": [
                zero + timedelta(seconds=int(t) - second + 1) if row % 2 else None
                for row, t in zip(rows, ts, strict=True)
            ],
        }
    )
    changed = frame.with_columns(
        pl.when(pl.col("t") >= cut)
        .then(1 - pl.col("is_attributed"))
        .otherwise(pl.col("is_attributed"))
        .alias("is_attributed"),
        pl.when(pl.col("t") >= cut)
        .then(
            pl.when(pl.col("attributed_time").is_null())
            .then(pl.from_epoch(pl.col("t") + 1, time_unit="s"))
            .otherwise(None)
        )
        .otherwise(pl.col("attributed_time"))
        .alias("attributed_time"),
    )
    columns = [*BASE, "ip_count", "ip_app_count"]

    def inputs(events: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
        features = history(events.select("row", "t", "ip", *BASE))
        train = sample_fit(label_rows(events), cut).join(features, on="row").sort("row")
        return train, features.filter(pl.col("t") >= cut).sort("row")

    assert not label_rows(frame).equals(label_rows(changed))
    train, valid = inputs(frame)
    changed_train, changed_valid = inputs(changed)
    assert train.equals(changed_train)
    np.testing.assert_array_equal(matrix(valid, columns), matrix(changed_valid, columns))
    model = fit(train, columns)
    assert model.num_trees() > 1
    np.testing.assert_array_equal(
        predict(model, valid, columns), predict(fit(changed_train, columns), changed_valid, columns)
    )
