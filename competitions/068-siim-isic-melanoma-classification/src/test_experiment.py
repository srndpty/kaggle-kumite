import sys
from pathlib import Path

import experiment
import numpy as np
import pandas as pd
import pytest
import torch
import training
from create_split import create_split
from PIL import Image
from torch import Tensor, nn

from kumite.quality_gates import SourceSpec, verify_export
from kumite.runs import RunStore


class Tiny(nn.Module):
    def __init__(self, width: int, *, pretrained: bool) -> None:
        super().__init__()
        self.head = nn.Linear(3 + width, 1)

    def forward(self, pixels: Tensor, meta: Tensor) -> Tensor:
        return self.head(torch.cat([pixels.mean((2, 3)), meta], dim=1)).squeeze(1)


def test_auc_and_predictions() -> None:
    labels = np.array([0, 0, 1, 1])
    assert experiment.score(labels, np.array([0.1, 0.2, 0.3, 0.4])) == 1.0
    with pytest.raises(ValueError, match="probability"):
        experiment.score(labels, np.array([0.1, 0.2, 0.3, np.inf]))


@pytest.mark.parametrize("variant", ["E01", "E03"])
def test_cv_selection_and_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variant: str
) -> None:
    monkeypatch.setattr(training, "ImageClassifier", Tiny)
    monkeypatch.setattr(training, "EPOCHS", 1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    data = tmp_path / "data"
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    (tmp_path / "quality-gates.toml").write_text("version = 2\n", encoding="utf-8")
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
            Image.fromarray(
                np.random.default_rng(int(image_id.split("_")[1])).integers(
                    0, 256, (16, 16, 3), dtype=np.uint8
                )
            ).save(directory / f"{image_id}.jpg")
    test[["image_name"]].assign(target=0.5).to_csv(data / "sample_submission.csv", index=False)
    reviewed = outputs / "reviewed-near-duplicates.csv"
    reviewed.write_text("image_a,image_b\n", encoding="utf-8")
    (data / "official-duplicates.csv").write_text(
        "image_name_1,image_name_2\nISIC_0,ISIC_2\n", encoding="utf-8"
    )
    split = outputs / "patient-duplicate-v1.csv"
    create_split(data, reviewed, split)
    valid = split.read_bytes()
    tampered = pd.read_csv(split)
    tampered.loc[2, ["group_id", "fold"]] = [
        "invented",
        (int(tampered["fold"].to_numpy()[0]) + 1) % 5,
    ]
    tampered.to_csv(split, index=False)
    with pytest.raises(ValueError, match="duplicate audit"):
        experiment.contract(split)
    split.write_bytes(valid)
    plan = tmp_path / "selection.toml"
    plan.write_text(
        f'candidates = ["{variant}"]\ntolerance = 0.001\n[variants]\n{variant} = "{variant}"\n'
    )

    def invoke(*args: str) -> None:
        monkeypatch.setattr(sys, "argv", ["experiment.py", *args])
        experiment.main()

    invoke("cv", "--run", variant)
    invoke("select")
    options: tuple[str, ...] = ()
    if variant == "E03":
        plan = tmp_path / "selection-p6.toml"
        plan.write_text(
            'candidates = ["S00", "S01"]\ntolerance = 0.001\nparent_run = "E03"\n'
            '[variants]\nS00 = "E03"\nS01 = "E03-flip"\n'
        )
        options = ("--plan", str(plan), "--receipt", str(outputs / "selection-p6.json"))
        invoke("cv", "--run", "S00", *options)
        invoke("cv", "--run", "S01", *options)
        invoke("select", *options)
        store = RunStore(tmp_path)
        np.testing.assert_array_equal(
            store.load_array("E03", "oof.npy"), store.load_array("S00", "oof.npy")
        )
    invoke("export", "--run", "F00", *options)
    export_store = RunStore(outputs / "exports")
    verify_export(export_store, "F00")
    submission = pd.read_csv(export_store.artifact_path("F00", "submission.csv"))
    assert submission["image_name"].tolist() == ["ISIC_100", "ISIC_101"]
    assert submission["target"].between(0, 1).all()
    candidate = "S01" if variant == "E03" else "E01"
    mapping = "E03-flip" if variant == "E03" else "E01"
    plan.write_text(plan.read_text().replace(f'{candidate} = "{mapping}"', f'{candidate} = "E00"'))
    with pytest.raises(ValueError, match="選定計画"):
        invoke("export", "--run", "F01", *options)


def test_image_classifier_accepts_images_with_and_without_metadata() -> None:
    from models import ImageClassifier

    images = torch.zeros((2, 3, 32, 32))
    for width in (0, 3):
        model = ImageClassifier(width, pretrained=False).eval()
        with torch.inference_mode():
            logits = model(images, torch.zeros((2, width)))
        assert logits.shape == (2,)
        assert torch.isfinite(logits).all()


def test_image_training_reloads_fusion_and_checks_jpeg_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kumite.provenance import file_sha256

    monkeypatch.setattr(training, "ImageClassifier", Tiny)
    monkeypatch.setattr(training, "EPOCHS", 1)
    device = torch.device("cpu")
    train = pd.DataFrame(
        {
            "image_name": ["ISIC_1", "ISIC_2"],
            "target": [0, 1],
            "age_approx": [40.0, 60.0],
            "sex": ["male", "female"],
            "anatom_site_general_challenge": ["head", "leg"],
        }
    )
    query = train.drop(columns="target").assign(age_approx=[1000.0, 1000.0])
    digests = {}
    for name in train["image_name"]:
        path = tmp_path / f"{name}.jpg"
        Image.new("RGB", (8, 8)).save(path)
        digests[f"{tmp_path.name}/{path.name}"] = file_sha256(path)
    weights = tmp_path / "final.model"
    before = training.fit_model(
        "E02", train, tmp_path, digests=digests, seed=42, device=device, save=weights
    )
    assert weights.with_suffix(".loss.json").is_file()
    digest = file_sha256(weights)
    restored = training.load_predictor(
        "E02",
        weights,
        digest,
        digests=digests,
        device=device,
        metadata_digest=file_sha256(weights.with_suffix(".metadata.joblib")),
    )
    np.testing.assert_array_equal(before(query, tmp_path), restored(query, tmp_path))
    import joblib

    transformer = joblib.load(weights.with_suffix(".metadata.joblib"))
    assert (
        transformer.named_transformers_["age"].named_steps["simpleimputer"].statistics_[0] == 50.0
    )
    weights.write_bytes(b"modified after verification")
    with pytest.raises(ValueError, match="fingerprint"):
        training.load_predictor("E02", weights, digest, digests=digests, device=device)
    (tmp_path / "ISIC_1.jpg").write_bytes(b"modified after manifest")
    with pytest.raises(ValueError, match="fingerprint"):
        restored(query, tmp_path)


def test_weighted_loss_and_flip_use_finite_logits_in_eval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kumite.provenance import file_sha256

    device = torch.device("cpu")
    base_loss = training.weighted_bce("E00", device)
    weighted = training.weighted_bce("E03", device)
    logits = torch.zeros(1)
    torch.testing.assert_close(weighted(logits, torch.zeros(1)), base_loss(logits, torch.zeros(1)))
    torch.testing.assert_close(
        weighted(logits, torch.ones(1)), 5 * base_loss(logits, torch.ones(1))
    )

    class Asymmetric(nn.Module):
        def forward(self, pixels: Tensor, meta: Tensor) -> Tensor:
            assert not self.training
            return pixels[:, 0, 0, 0]

    image = tmp_path / "ISIC_1.jpg"
    Image.fromarray(np.tile(np.array([0, 255], dtype=np.uint8), (16, 8))).save(image)
    supplied = torch.zeros(3, 2, 2)
    supplied[:, :, 1] = 2
    monkeypatch.setattr(training, "TRANSFORM", lambda _: supplied)
    rows = pd.DataFrame({"image_name": ["ISIC_1"]})
    digests = {f"{tmp_path.name}/{image.name}": file_sha256(image)}

    def features(frame: pd.DataFrame) -> np.ndarray:
        return np.empty((len(frame), 0))

    model = Asymmetric()

    def predictor(horizontal_flip: bool):
        return training.image_predictor(
            model, features, digests=digests, device=device, horizontal_flip=horizontal_flip
        )

    np.testing.assert_allclose(predictor(False)(rows, tmp_path), [0.5])
    np.testing.assert_allclose(
        predictor(True)(rows, tmp_path), [float((torch.sigmoid(torch.tensor(2.0)) + 0.5) / 2)]
    )
    supplied[:, :, 1] = torch.inf
    with pytest.raises(ValueError, match="flipped logits"):
        predictor(True)(rows, tmp_path)
