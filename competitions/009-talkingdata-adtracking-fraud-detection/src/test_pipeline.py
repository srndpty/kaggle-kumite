"""厳密な過去限定特徴と最終提出の回帰テスト。"""

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from experiment import probabilities
from prepare import DAY, history, sample_fit

from kumite.provenance import file_sha256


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
    assert json.loads((export / "holdout.json").read_text())["rows"] == 2
    with (prepared / "features-0.parquet").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="fingerprint"):
        call("select", "p6")
