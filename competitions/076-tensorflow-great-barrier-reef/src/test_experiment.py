import csv
import json
from hashlib import sha256
from pathlib import Path
from typing import Any

import experiment
import pytest

from kumite.experiments import ExperimentRecord


def design_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    labels = tmp_path / "train.csv"
    with labels.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("video_id", "video_frame", "sequence", "image_id", "annotations"))
        writer.writerow((0, 0, 1, "0-0", "[{'x': 1, 'y': 1, 'width': 3, 'height': 3}]"))
        for video in (1, 2):
            for frame in (0, 1):
                writer.writerow((video, frame, 1, f"{video}-{frame}", "[]"))
    path = tmp_path / "splits.json"
    monkeypatch.setattr(experiment, "ANNOTATIONS", labels)
    monkeypatch.setattr(experiment, "SPLITS", path)
    return path


@pytest.mark.parametrize(
    "mutation", [None, "video", "validation", "train", "duplicate", "manifest"]
)
def test_cv_requires_exact_partition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str | None
) -> None:
    path = design_files(tmp_path, monkeypatch)
    monkeypatch.setattr(experiment, "COMP", tmp_path)
    monkeypatch.setattr(experiment, "OUT", tmp_path)
    labels_hash = sha256(experiment.ANNOTATIONS.read_bytes()).hexdigest()
    pixels = {"0-0": "held", "1-0": "duplicate", "1-1": "one", "2-0": "duplicate", "2-1": "two"}
    manifest = json.dumps(
        {"archive_sha256": "archive", "annotations_sha256": labels_hash, "pixels": pixels}
    ).encode()
    (tmp_path / "pixel-audit.sha256").write_text(sha256(manifest).hexdigest())
    (tmp_path / "pixels.json").write_bytes(manifest + (b" " if mutation == "manifest" else b""))
    split: dict[str, Any] = {
        "version": "video-v1",
        "holdout_video": 0,
        "folds": [
            {
                "validation_video": 1,
                "train": ["2-1"],
                "validation": ["1-0", "1-1"],
                "excluded_duplicates": ["2-0"],
            },
            {
                "validation_video": 2,
                "train": ["1-1"],
                "validation": ["2-0", "2-1"],
                "excluded_duplicates": ["1-0"],
            },
        ],
    }
    fold = split["folds"][0]
    if mutation == "video":
        fold["train"].append("1-0")
    elif mutation == "validation":
        fold["validation"].remove("1-1")
    elif mutation == "train":
        fold["train"].remove("2-1")
    elif mutation == "duplicate":
        fold["train"].append("2-0")
        fold["excluded_duplicates"].clear()
    path.write_text(json.dumps(split), encoding="utf-8")
    if mutation:
        with pytest.raises(ValueError, match=r"split|fingerprint mismatch"):
            experiment.load_design("archive")
    else:
        rows, holdout, folds = experiment.load_design("archive")
        assert len(rows) == 5
        assert holdout == 0
        assert folds == [(["2-1"], ["1-0", "1-1"]), (["1-1"], ["2-0", "2-1"])]


def test_p6_rejects_changed_p4_receipt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(experiment, "COMP", tmp_path)
    monkeypatch.setattr(experiment, "OUT", tmp_path)
    receipt = tmp_path / "selection-p4.json"
    receipt.write_bytes(b'{"winner":"E01"}')
    digest = sha256(receipt.read_bytes()).hexdigest()
    (tmp_path / "selection-p6.toml").write_text(
        f'candidates = ["E01-final"]\ntolerance = 0.0\np4_winner = "E01"\n'
        f'p4_selection_sha256 = "{digest}"\n',
    )
    assert experiment.load_plan("p6").candidates == ("E01-final",)
    receipt.write_bytes(b'{"winner":"E02"}')
    with pytest.raises(ValueError, match="P4 selection receipt"):
        experiment.load_plan("p6")


def test_cv_assessor_rejects_altered_oof_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    design_files(tmp_path, monkeypatch)
    rows = {row.image_id: row for row in experiment.read_annotations(experiment.ANNOTATIONS)}
    assess = experiment.make_assessor(rows, [["1-0", "1-1"]], "data", "split")
    record = ExperimentRecord(
        competition_id="076",
        run_id="E00",
        metric=experiment.METRIC,
        greater_is_better=True,
        data_version="fixture",
        data_hash="data",
        split_version="video-v1",
        split_hash="split",
        seed=42,
        hypothesis="fixture",
        changed_one_thing="none",
        model="fixture",
        params={},
        inputs={},
        fold_scores=[0.0],
        oof_score=0.0,
        runtime_sec=0.0,
        code_version="fixture",
    )
    oof = tmp_path / experiment.OOF
    experiment.save_predictions(oof, [("1-0", []), ("1-1", [])])
    assert assess(lambda _: oof, record) == ([0.0], 0.0)
    experiment.save_predictions(oof, [("1-0", []), ("2-1", [])])
    with pytest.raises(ValueError, match="OOF IDs"):
        assess(lambda _: oof, record)
