import csv
import json
from pathlib import Path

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


@pytest.mark.parametrize("include_leak", [False, True])
def test_cv_rejects_video_overlap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, include_leak: bool
) -> None:
    path = design_files(tmp_path, monkeypatch)
    training = ["2-0", "2-1", "1-0"] if include_leak else ["2-0", "2-1"]
    path.write_text(
        json.dumps(
            {
                "version": "video-v1",
                "holdout_video": 0,
                "folds": [
                    {"validation_video": 1, "train": training, "validation": ["1-0", "1-1"]},
                    {"validation_video": 2, "train": ["1-0", "1-1"], "validation": ["2-0", "2-1"]},
                ],
            }
        ),
        encoding="utf-8",
    )
    if include_leak:
        with pytest.raises(ValueError, match="video-level split"):
            experiment.load_design()
    else:
        rows, holdout, folds = experiment.load_design()
        assert len(rows) == 5
        assert holdout == 0
        assert len(folds) == 2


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
