"""顧客履歴から保存済みモデルの提出までの回帰検証。"""

import sys
from datetime import date
from pathlib import Path

import experiment
import numpy as np
import pandas as pd
import polars as pl
import prepare
import pytest
from experiment import components, matrix, recipe, score
from prepare import CATS, DATE, ID, customer_features

from kumite.quality_gates import verify_export
from kumite.runs import RunStore


def reference(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    def totals(values: np.ndarray) -> tuple[float, float]:
        ordered = pd.DataFrame({"y": y, "p": values}).sort_values("p", ascending=False)
        w = ordered.y.map({0: 20, 1: 1})
        pos = ordered.y.sum()
        g = (((ordered.y * w).cumsum() / pos - (w / w.sum()).cumsum()) * w).sum()
        capture = ordered.loc[w.cumsum() <= int(0.04 * w.sum()), "y"].sum() / pos
        return float(g), float(capture)

    g, d = totals(p)
    perfect, _ = totals(y)
    return g / perfect, d


@pytest.mark.parametrize("ties", [True, False])
def test_metric_reference_with_ties_and_weighted_boundary(ties: bool) -> None:
    rng = np.random.default_rng(42)
    y = rng.integers(0, 2, size=350)
    p = rng.random(len(y))
    if ties:
        p = p.round(1)
    np.testing.assert_allclose(components(y, p), reference(y, p), rtol=0, atol=1e-14)
    # 1 + 20 = 21 が境界に収まり、続く陽性は境界の外にある。
    boundary = np.array([1, 0, 1] + [0] * 26 + [1])
    assert components(boundary, np.linspace(1, 0, len(boundary)))[1] == pytest.approx(1 / 3)
    with pytest.raises(ValueError, match="Invalid probability"):
        score(y, np.full(len(y), np.nan))


def test_history_order_conflicts_and_unknown_category() -> None:
    statements = pl.DataFrame(
        {
            ID: ["a", "a", "b", "a"],
            DATE: [date(2018, 2, 1), date(2018, 1, 1), date(2018, 2, 1), date(2018, 2, 1)],
            "B_30": ["v", "u", "new", "v"],
            "P_2": [1.0, None, 0.2, 1.0],
        }
    )
    result, duplicates = customer_features(statements)
    assert duplicates == 1
    assert result["history_length"].to_list() == [2, 1]
    assert result["mean_P_2"].to_list() == pytest.approx([1, 0.2])
    assert result["delta_P_2"].null_count() == 2
    assert result["missing_P_2"].to_list() == [0.5, 0]
    with pytest.raises(ValueError, match="Conflicting"):
        customer_features(statements.with_columns(pl.Series("P_2", [1.0, 0.0, 0.2, 2.0])))
    with pytest.raises(ValueError, match="Outcome"):
        customer_features(statements.with_columns(pl.lit(1).alias("target")))
    dictionary = experiment.fit_categories(result.head(1))
    bounded = matrix(result, recipe("E00", result), dictionary)
    assert np.isnan(bounded[1, recipe("E00", result).columns.index("last_B_30")])


def write_statements(path: Path, ids: list[str]) -> None:
    entries = [(customer, seq) for customer in ids for seq in (1, 2)]
    pl.DataFrame(
        {
            ID: [customer for customer, _ in entries],
            DATE: [f"2018-0{seq}-01" for _, seq in entries],
            **{name: [str(seq % 2) for _, seq in entries] for name in CATS},
            "P_2": [float(i % 13) / 20 for i, _ in enumerate(entries)],
        }
    ).write_csv(path)


def test_quality_gate_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    labeled = [f"train-{i:02}" for i in range(40)]
    unlabeled = ["test-01", "test-02", "test-03"]
    write_statements(raw / "train_data.csv", labeled)
    write_statements(raw / "test_data.csv", unlabeled)
    pl.DataFrame({ID: labeled, "target": [0, 1] * 20}).write_csv(raw / "train_labels.csv")
    pl.DataFrame({ID: unlabeled[::-1], "prediction": [0.5] * 3}).write_csv(
        raw / "sample_submission.csv"
    )
    monkeypatch.setattr(prepare, "SIZES", {p.name: p.stat().st_size for p in raw.iterdir()})
    monkeypatch.setattr(experiment, "SIZES", prepare.SIZES)
    monkeypatch.setitem(experiment.PARAMS, "n_estimators", 4)
    monkeypatch.setitem(experiment.PARAMS, "min_child_samples", 2)
    output = tmp_path / "outputs"
    build = output / "prepared"
    prepare.prepare(raw, build)
    (tmp_path / "quality-gates.toml").write_text("version = 2\n")
    p4 = tmp_path / "selection.toml"
    p4.write_text('candidates = ["E00"]\n[variants]\nE00 = "E00"\n')
    p6 = tmp_path / "selection-p6.toml"
    p6.write_text(
        'candidates = ["S00", "S01"]\nparent = "E00"\n[variants]\nS00 = "E00"\nS01 = "E00+missing"\n'
    )
    monkeypatch.setattr(experiment, "COMP", tmp_path)
    monkeypatch.setattr(experiment, "OUTPUT", output)
    monkeypatch.setattr(experiment, "P4", p4)
    monkeypatch.setattr(experiment, "P6", p6)
    split = pl.read_parquet(build / "split.parquet")
    holdout = pl.read_parquet(build / "holdout.parquet")
    assert split[ID].n_unique() == split.height == 32
    assert holdout[ID].n_unique() == holdout.height == 8
    assert not set(split[ID]) & set(holdout[ID])

    def run(action: str, stage: str, name: str | None = None) -> None:
        args = ["experiment", action, "--raw", str(raw), "--stage", stage]
        if name:
            args.extend(["--run", name])
        monkeypatch.setattr(sys, "argv", args)
        experiment.main()

    run("cv", "p4", "E00")
    run("select", "p4")
    run("cv", "p6", "S00")
    run("cv", "p6", "S01")
    run("select", "p6")
    run("export", "p6", "F00")
    export = RunStore(output / "exports")
    verify_export(export, "F00")
    submission = pl.read_csv(export.artifact_path("F00", "submission.csv"))
    assert submission[ID].to_list() == unlabeled[::-1]
    with (build / "train.parquet").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="fingerprint"):
        run("select", "p6")
