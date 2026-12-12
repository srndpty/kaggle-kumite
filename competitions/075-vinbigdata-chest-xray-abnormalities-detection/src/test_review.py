import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import pytest
from assets import Image, Registration, Split, dicom_bytes, fold_targets, load_active
from metric import NO_FINDING, Box, annotation_truth, average_precision, mean_average_precision
from plan import recipes, stage_plan
from postprocess import postprocess
from prepare import assign, groups
from preprocess import normalize
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian

BOX: Box = (0.0, 0.0, 10.0, 10.0)


def row(image: str, reader: str, label: int, x0: int = 0, x1: int = 10) -> dict[str, str]:
    return {
        "image_id": image,
        "rad_id": reader,
        "class_id": str(label),
        "x_min": str(x0),
        "x_max": str(x1),
        "y_min": "0",
        "y_max": "10",
    }


def test_reader_merging_and_frozen_evaluation() -> None:
    annotations = [
        row("a", "r1", 0),
        row("a", "r2", 0, 2, 12),
        row("a", "r1", 0, 40, 50),
        row("a", "r2", 0, 41, 51),
        row("b", "r1", 14),
    ]
    frozen = annotation_truth(annotations)
    baseline_train = annotation_truth(annotations, exact=True)
    treatment_train = annotation_truth(annotations)
    assert len(baseline_train[0]["a"]) == 4
    assert treatment_train[0]["a"] == [(1, 0, 11, 10), (40.5, 0, 50.5, 10)]
    assert frozen[14] == {"b": [NO_FINDING]}
    treatment_train[0]["a"].clear()
    baseline_train[0].clear()
    assert annotation_truth(annotations) == frozen
    # Opposite ends have IoU < 0.5, so one linking reader cannot collapse all three.
    bridge = annotation_truth(
        [row("a", "r1", 0), row("a", "r2", 0, 3, 13), row("a", "r3", 0, 6, 16)]
    )
    assert len(bridge[0]["a"]) == 2


def test_best_iou_already_claimed_is_false_positive() -> None:
    alternative = (3.0, 0.0, 13.0, 10.0)
    almost_same = (1.0, 0.0, 11.0, 10.0)
    assert (
        average_precision([("a", 0.9, BOX), ("a", 0.8, almost_same)], {"a": [BOX, alternative]})
        == 0.5
    )
    assert average_precision(
        [("a", 0.9, BOX), ("a", 0.8, almost_same), ("a", 0.7, alternative)],
        {"a": [BOX, alternative]},
    ) == pytest.approx(5 / 6)


def test_exact_boundary_and_confidence_ties() -> None:
    assert average_precision([("a", 1, (0, 0, 4, 10))], {"a": [BOX]}) == 0
    assert average_precision([("a", 1, (0, 0, 4.01, 10))], {"a": [BOX]}) == 1
    tied = [("z", 0.5, BOX), ("a", 0.5, BOX)]
    assert average_precision(tied, {"z": [BOX]}) == 0.5
    assert average_precision(tied[::-1], {"z": [BOX]}) == 0.5


@pytest.mark.parametrize(
    "label,key,score,box",
    [
        (15, "0", 0.5, BOX),
        (0, "unknown", 0.5, BOX),
        (0, "0", float("nan"), BOX),
        (0, "0", 1.01, BOX),
        (0, "0", -0.01, BOX),
        (0, "0", 0.5, (0, 0, 0, 4)),
        (0, "0", 0.5, (-1, 0, 4, 4)),
        (0, "0", 0.5, (0, 0, float("inf"), 4)),
        (14, "14", 0.5, (0, 0, 2, 2)),
        (0, "0", 0.5, (0, 0, 21, 2)),
    ],
)
def test_invalid_prediction(label: int, key: str, score: float, box: Box) -> None:
    truth = annotation_truth([row(str(i), "r", i) for i in range(15)])
    with pytest.raises(ValueError):
        mean_average_precision(
            {label: [(key, score, box)]}, truth, dimensions={str(i): (20, 20) for i in range(15)}
        )


def test_no_finding_pixel_and_raw_nms_ablation() -> None:
    truth = annotation_truth([row(str(i), "r", i) for i in range(15)])
    assert mean_average_precision(
        {14: [("14", 0.7, NO_FINDING)]}, truth, dimensions={str(i): (20, 20) for i in range(15)}
    ) == pytest.approx(1 / 15)
    assert postprocess([(0, 0.04, BOX)], width=20, height=20, nms=0.5) == [(14, 0.96, NO_FINDING)]
    raw = [(0, 0.9, BOX), (0, 0.8, (4.0, 0.0, 14.0, 10.0)), (1, 0.7, BOX)]
    assert postprocess(raw, width=20, height=20, nms=0.5) == raw
    assert postprocess(raw, width=20, height=20, nms=0.35) == [raw[0], raw[2]]
    with pytest.raises(ValueError, match="pre-NMS"):
        postprocess([(0, 0.01, (0, 0, 30, 30))], width=20, height=20, nms=0.5)


@pytest.mark.parametrize("field", ["pixels", "patient", "sha256", "partition", "annotation"])
def test_registered_assets_reject_self_consistent_changes(tmp_path: Path, field: str) -> None:
    annotations = tmp_path / "train.csv"
    annotations.write_bytes(b"image_id\na\n")
    images: dict[str, Image] = {
        str(i): {"patient": "", "pixels": str(i), "sha256": "untouched", "partition": ""}
        for i in range(10)
    }
    assign(images)
    annotation_sha = hashlib.sha256(annotations.read_bytes()).hexdigest()
    split = tmp_path / "split.json"

    def write() -> None:
        split.write_text(
            json.dumps(
                {"split_version": "v1", "annotations_sha256": annotation_sha, "images": images}
            ),
            encoding="utf-8",
        )

    write()
    expected: Registration = {
        "split_version": "v1",
        "split_sha256": hashlib.sha256(split.read_bytes()).hexdigest(),
        "annotations_sha256": annotation_sha,
        "sample_sha256": "a" * 64,
    }
    load_active(annotations, split, expected)
    if field == "pixels":
        images["0"]["pixels"] = images["1"]["pixels"]
        assign(images)
    elif field == "patient":
        images["0"]["patient"] = "forged"
    elif field == "sha256":
        images["0"]["sha256"] = "forged"
    elif field == "partition":
        images["0"]["pixels"] = "new-group"
        assign(images)
        images["0"]["partition"], images["1"]["partition"] = (
            images["1"]["partition"],
            images["0"]["partition"],
        )
    else:
        annotations.write_bytes(b"image_id\nb\n")
    write()
    with pytest.raises(ValueError, match="fingerprint"):
        load_active(annotations, split, expected)


def test_dicom_consumer_reads_checked_archive_member() -> None:
    raw = b"raw observation"
    expected: Image = {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "patient": "",
        "pixels": "",
        "partition": "0",
    }
    for content in [raw, b"replaced"]:
        file = io.BytesIO()
        with ZipFile(file, "w") as archive:
            archive.writestr("train/a.dicom", content)
        with ZipFile(file) as archive:
            if content == raw:
                assert dicom_bytes(archive, "a", expected) == raw
            else:
                with pytest.raises(ValueError, match="DICOM fingerprint"):
                    dicom_bytes(archive, "a", expected)


def test_groups_patient_and_pixel_transitive_and_single_identifier() -> None:
    def image(patient: str, pixels: str) -> Image:
        return {"patient": patient, "pixels": pixels, "sha256": "", "partition": ""}

    singleton = {"a": image("constant", "x"), "b": image("constant", "y")}
    assert len(set(groups(singleton).values())) == 2
    mixed = {"a": image("p", "x"), "b": image("p", "y"), "c": image("q", "y"), "d": image("r", "z")}
    result = groups(mixed)
    assert result["a"] == result["b"] == result["c"] != result["d"]


def test_selection_binds_exact_recipes_and_nms_only() -> None:
    p4 = recipes("P4")
    assert {key for key in p4["E00"] if p4["E00"][key] != p4["E03"][key]} == {"nms"}
    assert stage_plan("P4", {key: key for key in p4}).candidates == ("E00", "E01", "E02", "E03")
    assert stage_plan("P6", {"E04": "E04", "E05": "E05"}, p4_recipe="E03").candidates == (
        "E04",
        "E05",
    )
    with pytest.raises(ValueError):
        stage_plan("P4", {"E00": "E00"})


def test_active_fold_training_recipe_cannot_change_assessment() -> None:
    def image(partition: str) -> Image:
        return {"patient": "", "pixels": partition, "sha256": "", "partition": partition}

    split: Split = {
        "split_version": "v1",
        "annotations_sha256": "",
        "images": {"training": image("1"), "assessment": image("0"), "sealed": image("holdout")},
    }
    rows = [row(key, "r1", 0) for key in split["images"]]
    rows.extend([row("assessment", "r2", 0, 2, 12), row("training", "r2", 0, 2, 12)])
    train_exact, assess_exact = fold_targets(split, rows, "0", merge_training=False)
    train_merge, assess_merge = fold_targets(split, rows, "0", merge_training=True)
    assert train_exact[0] == {"training": [(0, 0, 10, 10), (2, 0, 12, 10)]}
    assert train_merge[0] == {"training": [(1, 0, 11, 10)]}
    assert assess_exact[0] == assess_merge[0] == {"assessment": [(1, 0, 11, 10)]}
    altered = [
        dict(item, class_id="1") if item["image_id"] == "assessment" else item for item in rows
    ]
    train, assess = fold_targets(split, altered, "0", merge_training=True)
    assert train == train_merge
    assert assess != assess_merge


def test_registered_intensity_range_is_not_silent_clipping() -> None:
    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.Rows, ds.Columns = 1, 2
    ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, 14, 13
    ds.PixelRepresentation, ds.SamplesPerPixel = 0, 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.PixelData = b"\x03\x00\x07\x42"
    # Decoder output mirrors the measured source case, where a compressed decoder emitted
    # a value above BitsStored. Uncompressed pydicom would mask unused bits.
    from unittest.mock import PropertyMock, patch

    import numpy as np

    with patch.object(Dataset, "pixel_array", new_callable=PropertyMock) as decoded:
        decoded.return_value = np.array([[3, 16903]], dtype=np.uint16)
        with pytest.raises(ValueError, match="declared range"):
            normalize(ds, percentile=False)
        output = normalize(ds, percentile=False, extend_known_range=True)
        assert output[0, 1] == pytest.approx(16903 / 32767)
        decoded.return_value = np.array([[3, 16904]], dtype=np.uint16)
        with pytest.raises(ValueError, match="no longer matches"):
            normalize(ds, percentile=False, extend_known_range=True)
