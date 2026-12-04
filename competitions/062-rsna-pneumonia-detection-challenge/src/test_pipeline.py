import csv
import io
import json
from typing import cast
from zipfile import ZipFile

import experiment
import numpy as np
import pytest
import torch
from audit_review import reference_image
from experiment import image_scores, load_prepared, submission
from model import (
    MAX_BOXES,
    flip_boxes,
    pack,
    postprocess,
    predict,
    validate_checkpoint,
    validate_prediction_batch,
)
from prepare import (
    CACHE_SIDE,
    CLASSES,
    LABELS,
    SAMPLE,
    SPLIT,
    box_scale,
    normal_pixels,
    prepare,
    size_for,
    split_rows,
    versions,
)
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid
from torchvision.models.detection.faster_rcnn import FasterRCNN

from kumite.provenance import file_sha256


def test_pixel_polarity_and_coordinate_round_trip():
    ramp = np.arange(100, dtype=np.uint16).reshape(10, 10)
    bright = normal_pixels(ramp, "MONOCHROME2")
    dark = normal_pixels(ramp, "MONOCHROME1")
    np.testing.assert_allclose(bright.astype(int) + dark, 255, atol=1)
    boxes = np.array([[30, 40, 80, 105]])
    w, h = size_for(301, 601, 512)
    scaled = box_scale(boxes, 301, 601, 512)
    np.testing.assert_allclose(flip_boxes(flip_boxes(scaled, w), w), scaled, atol=0.0001)
    np.testing.assert_allclose(scaled * [301 / w, 601 / h, 301 / w, 601 / h], boxes)


def test_official_image_scores():
    truth = [[0, 0, 10, 10]]
    empty = np.zeros((0, 5))
    assert image_scores([], empty) is None
    boundary = pack(np.array([[0, 0, 4, 10]]), np.array([0.9]))
    np.testing.assert_array_equal(image_scores(truth, boundary), np.zeros(8))
    duplicates = pack(np.array(truth * 2), np.array([0.9, 0.8]))
    np.testing.assert_array_equal(image_scores(truth, duplicates), np.full(8, 0.5))
    np.testing.assert_array_equal(image_scores([], duplicates), np.zeros(8))
    np.testing.assert_array_equal(image_scores(truth, empty), np.zeros(8))
    np.testing.assert_array_equal(
        image_scores(truth, postprocess(duplicates, 0.25, 0.5)), np.ones(8)
    )


def test_patient_and_pixel_groups():
    rows: list[dict] = [
        {"partition": "train", "patient": str(i), "pixels": str(i), "class": str(i % 3)}
        for i in range(90)
    ]
    rows[3]["patient"] = rows[0]["patient"]
    rows.append({"partition": "test", "patient": "", "pixels": "3", "class": ""})
    rows[7]["pixels"] = rows[4]["pixels"]
    split_rows(rows)
    assert rows[0]["fold"] == rows[3]["fold"] == -2
    assert rows[4]["fold"] == rows[7]["fold"] >= -1
    assert {r["fold"] for r in rows} == {-2, -1, 0, 1, 2}


def test_cache_fingerprint_and_submission_order(tmp_path):
    archive = tmp_path / "official.zip"
    archive.write_bytes(b"fixture")
    rows = [{"id": "a"}, {"id": "b"}]
    path = tmp_path / "prepared"
    path.mkdir()
    (path / "rows.json").write_text(json.dumps(rows), encoding="utf-8")
    pixels = path / "pixels.npy"
    np.save(pixels, np.zeros((len(rows), CACHE_SIDE, CACHE_SIDE), dtype=np.uint8))
    manifest = {
        "source": versions(),
        "split": SPLIT,
        "official": file_sha256(archive),
        "files": {f.name: file_sha256(f) for f in path.iterdir()},
    }
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert load_prepared(path, archive).rows == rows
    with pixels.open("ab") as file:
        file.write(b"x")
    with pytest.raises(ValueError, match="Pixel cache fingerprint"):
        load_prepared(path, archive)
    out = tmp_path / "submission.csv"
    submission(out, rows, np.array([1, 0]), np.zeros((2, MAX_BOXES, 5), dtype=np.float32))
    with out.open(newline="", encoding="utf-8") as file:
        assert list(csv.reader(file)) == [["patientId", "PredictionString"], ["b", ""], ["a", ""]]


@pytest.mark.parametrize("invalid_target", [False, True])
def test_prepare_creates_parent_from_stage2_zip(tmp_path, invalid_target):
    archive = tmp_path / "stage2.zip"
    labels = ["patientId,x,y,width,height,Target"]
    classes = ["patientId,class"]
    detail = ("Lung Opacity", "Normal", "No Lung Opacity / Not Normal")
    with ZipFile(archive, "w") as z:
        for i in range(47):
            dataset = Dataset()
            dataset.file_meta = FileMetaDataset()
            dataset.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
            dataset.SOPClassUID = SecondaryCaptureImageStorage
            dataset.SOPInstanceUID = generate_uid()
            dataset.PatientID = str(i)
            dataset.Rows = dataset.Columns = 8
            dataset.SamplesPerPixel = 1
            dataset.PhotometricInterpretation = "MONOCHROME1" if i % 2 else "MONOCHROME2"
            dataset.BitsAllocated = dataset.BitsStored = 8
            dataset.HighBit = 7
            dataset.PixelRepresentation = 0
            dataset.PixelData = (np.arange(64, dtype=np.uint8) + i).tobytes()
            buffer = io.BytesIO()
            dataset.save_as(buffer, enforce_file_format=True)
            partition = "train" if i < 45 else "test"
            z.writestr(f"stage_2_{partition}_images/{i}.dcm", buffer.getvalue())
            if partition == "train":
                labels.append(f"{i},1,1,4,4,1" if i % 3 == 0 else f"{i},,,,,0")
                classes.append(f"{i},{detail[1 if invalid_target and i == 0 else i % 3]}")
        z.writestr(LABELS, "\n".join(labels))
        z.writestr(CLASSES, "\n".join(classes))
        z.writestr(SAMPLE, "patientId,PredictionString\n46,\n45,\n")
    prepared = tmp_path / "outputs" / "prepared"
    if invalid_target:
        with pytest.raises(ValueError, match="Detailed class disagrees with Target"):
            prepare(archive, prepared)
        return
    prepare(archive, prepared)
    data = load_prepared(prepared, archive)
    assert data.pixels.shape == (47, CACHE_SIDE, CACHE_SIDE)
    assert [r["id"] for r in data.rows if r["partition"] == "test"] == ["46", "45"]
    assert {r["fold"] for r in data.rows if r["partition"] == "train"} == {-1, 0, 1, 2}


@pytest.mark.parametrize(
    "run, donor", [("E01", "E00"), ("E02", "E00"), ("S01", "E00"), ("S01", "E03")]
)
def test_candidate_reuse_verifies_contract_before_reading(run, donor, monkeypatch):
    class Store:
        def input_hashes(self, parent, *names):
            assert parent == donor
            return {name: "hash" for name in names}

    store = cast(experiment.RunStore, Store())
    expected = experiment.ExecutionContract(
        "original", experiment.settings(experiment.P4[donor], "weights")
    )

    def verify(_store, parent, contract):
        assert parent == donor
        if contract != expected:
            raise ValueError("sealed contract differs")

    monkeypatch.setattr(experiment, "verify_parent_execution", verify)
    names = experiment.model_dependencies(store, run, donor, "original", "weights", 3)
    assert list(names) == (
        ["raw.npy", "fold-0.pth", "fold-1.pth", "fold-2.pth"] if run == "S01" else ["raw.npy"]
    )
    for data, weights in (("different split", "weights"), ("original", "different weights")):
        with pytest.raises(ValueError, match="sealed contract differs"):
            experiment.model_dependencies(store, run, donor, data, weights, 3)


@pytest.mark.parametrize("epoch", [-1, 9, True, 2.0])
def test_checkpoint_invalid_epoch(epoch):
    with pytest.raises(ValueError, match="checkpoint epoch"):
        validate_checkpoint({"epoch": epoch, "contract": {}}, {}, 8)


@pytest.mark.parametrize("key", ["rows", "device", "size", "lr"])
def test_checkpoint_rejects_different_training_contract(key):
    expected = {"rows": "split", "device": "cpu", "size": 512, "lr": 0.001}
    assert validate_checkpoint({"epoch": 8, "contract": expected}, expected, 8) == 8
    with pytest.raises(ValueError, match="training contract differs"):
        validate_checkpoint({"epoch": 4, "contract": {**expected, key: None}}, expected, 8)


@pytest.mark.parametrize(
    "coordinate, score", [(float("nan"), 0.5), (float("inf"), 0.5), (0.0, float("nan")), (0.0, 1.1)]
)
def test_predict_rejects_invalid_output_before_filtering(coordinate, score):
    class Detector:
        def eval(self):
            pass

        def __call__(self, _images):
            return [
                {
                    "boxes": torch.tensor([[coordinate, 0.0, 0.0, 0.0]]),
                    "scores": torch.tensor([score]),
                }
            ]

    with pytest.raises(ValueError, match=r"coordinates|confidence"):
        predict(
            cast(FasterRCNN, Detector()),
            np.zeros((1, 8, 8), dtype=np.uint8),
            [{"width": 8, "height": 8}],
            np.array([0]),
            8,
            torch.device("cpu"),
        )


def test_prediction_batch_requires_exact_padding_and_dtype():
    validate_prediction_batch(np.zeros((1, MAX_BOXES, 5), dtype=np.float32), 1)
    with pytest.raises(ValueError, match="shape"):
        validate_prediction_batch(np.zeros((1, MAX_BOXES + 1, 5), dtype=np.float32), 1)
    with pytest.raises(ValueError, match="dtype"):
        validate_prediction_batch(np.zeros((1, MAX_BOXES, 5)), 1)


def test_checkpoint_resume_matches_continuous_training(tmp_path, monkeypatch):
    import model

    class TinyDetector(torch.nn.Module):
        def __init__(self, interrupt):
            super().__init__()
            self.backbone = torch.nn.Identity()
            self.weight = torch.nn.Parameter(torch.rand(()))
            self.calls = 0
            self.interrupt = interrupt

        def forward(self, images, _targets):
            self.calls += 1
            if self.interrupt and self.calls == 3:
                raise RuntimeError("simulated interruption")
            return {"loss": (self.weight * torch.rand(()) - images[0].mean()) ** 2}

    monkeypatch.setattr(model, "create_model", lambda *_: TinyDetector(False))
    rows = np.arange(8)
    pixels = np.stack([np.full((8, 8), i, dtype=np.uint8) for i in rows])
    records = [{"width": 8, "height": 8, "boxes": []} for _ in rows]
    args = (pixels, records, rows, 8, None, torch.device("cpu"))
    uninterrupted = model.fit(*args, epochs=3)
    checkpoint = tmp_path / "resume.pth"
    monkeypatch.setattr(model, "create_model", lambda *_: TinyDetector(True))
    with pytest.raises(RuntimeError, match="simulated interruption"):
        model.fit(*args, epochs=3, checkpoint=checkpoint)
    monkeypatch.setattr(model, "create_model", lambda *_: TinyDetector(False))
    resumed = model.fit(*args, epochs=3, checkpoint=checkpoint)
    torch.testing.assert_close(resumed.state_dict(), uninterrupted.state_dict(), rtol=0, atol=0)


def test_reference_metric_and_submission_geometry(tmp_path):
    empty = np.empty((0, 5), dtype=np.float32)
    assert reference_image([], empty) == []
    boxes = np.array([[0.0, 0.0, 4.0, 10.0, 0.8]], dtype=np.float32)
    assert reference_image([[0, 0, 10, 10]], boxes) == [0.0] * 8
    assert reference_image([], boxes) == [0.0] * 8
    predicted = pack(np.array([[1.5, 2.5, 8.5, 12.5]]), np.array([0.5]))
    path = tmp_path / "submission.csv"
    submission(path, [{"id": "test"}], np.array([0]), predicted[None])
    with path.open(newline="", encoding="utf-8") as stream:
        (row,) = csv.DictReader(stream)
    assert row["patientId"] == "test"
    assert list(map(float, row["PredictionString"].split())) == [0.5, 1.5, 2.5, 7.0, 10.0]
