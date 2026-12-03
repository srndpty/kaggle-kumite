import sys
from pathlib import Path

import experiment
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from kumite.quality_gates import SourceSpec, verify_export
from kumite.runs import RunStore


def test_auc_and_predictions() -> None:
    labels = np.array([0, 0, 1, 1])
    assert experiment.score(labels, np.array([0.1, 0.2, 0.3, 0.4])) == 1.0
    with pytest.raises(ValueError, match="probability"):
        experiment.score(labels, np.array([0.1, 0.2, 0.3, np.inf]))


def test_metadata_cv_selection_and_export(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = tmp_path / "data"
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    (tmp_path / "quality-gates.toml").touch()
    monkeypatch.setattr(experiment, "COMP", tmp_path)
    monkeypatch.setattr(experiment, "DATA", data)
    source_file = tmp_path / "source.txt"
    source_file.write_text("smoke", encoding="utf-8")
    monkeypatch.setattr(
        experiment,
        "candidate_source",
        lambda variant: SourceSpec(tmp_path, ("source.txt",), {"variant": variant}),
    )
    train = pd.DataFrame(
        {
            "image_name": [f"ISIC_{i}" for i in range(20)],
            "patient_id": [f"P{i}" for i in range(20)],
            "age_approx": [20.0, 70.0, np.nan, 75.0] * 5,
            "sex": ["male", "female", "male", None] * 5,
            "anatom_site_general_challenge": ["head", "leg", "leg", "head"] * 5,
            "target": [0, 1, 0, 1] * 5,
        }
    )
    test = train.drop(columns="target").iloc[:2].assign(image_name=["ISIC_100", "ISIC_101"])
    for name, frame in (("train", train), ("test", test)):
        directory = data / "jpeg" / name
        directory.mkdir(parents=True)
        frame.to_csv(data / f"{name}.csv", index=False)
        for image_id in frame["image_name"]:
            Image.new("RGB", (16, 16)).save(directory / f"{image_id}.jpg")
    test[["image_name"]].assign(target=0.5).to_csv(data / "sample_submission.csv", index=False)
    train[["image_name"]].assign(group_id=train["patient_id"], fold=np.repeat(range(5), 4)).to_csv(
        outputs / "patient-duplicate-v1.csv", index=False
    )
    (tmp_path / "selection.toml").write_text(
        'candidates = ["E01"]\ntolerance = 0.001\n[variants]\nE01 = "E01"\n',
        encoding="utf-8",
    )
    for args in (["cv", "--run", "E01"], ["select"], ["export", "--run", "F00"]):
        monkeypatch.setattr(sys, "argv", ["experiment.py", *args])
        experiment.main()
    export_store = RunStore(outputs / "exports")
    verify_export(export_store, "F00")
    submission = pd.read_csv(export_store.artifact_path("F00", "submission.csv"))
    assert submission["image_name"].tolist() == ["ISIC_100", "ISIC_101"]
    assert submission["target"].between(0, 1).all()


def test_image_classifier_accepts_images_with_and_without_metadata() -> None:
    import torch
    from models import ImageClassifier

    images = torch.zeros((2, 3, 32, 32))
    for width in (0, 3):
        model = ImageClassifier(width, pretrained=False).eval()
        with torch.inference_mode():
            logits = model(images, torch.zeros((2, width)))
        assert logits.shape == (2,)
        assert torch.isfinite(logits).all()
