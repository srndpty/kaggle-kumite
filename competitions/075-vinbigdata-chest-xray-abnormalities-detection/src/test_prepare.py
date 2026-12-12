import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest
from assets import Registration
from metric import annotation_truth, average_precision, mean_average_precision
from prepare import Image, assign, main
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian


@pytest.mark.parametrize("mutation", ["none", "coverage", "group", "holdout"])
def test_verify_entry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str) -> None:
    annotations = tmp_path / "train.csv"
    annotations.write_text("image_id\n" + "".join(f"{i}\n" for i in range(20)), encoding="utf-8")
    images: dict[str, Image] = {
        str(i): {"patient": "", "pixels": str(i // 2), "sha256": "", "partition": ""}
        for i in range(20)
    }
    assign(images)
    if mutation == "coverage":
        del images["0"]
    if mutation == "group":
        images["0"]["partition"] = "1" if images["1"]["partition"] == "0" else "0"
    if mutation == "holdout":
        for image in images.values():
            if image["partition"] == "holdout":
                image["partition"] = "0"
            elif image["partition"] == "0":
                image["partition"] = "holdout"
    bundle = tmp_path / "split.json"
    bundle.write_text(
        json.dumps(
            {
                "split_version": "v1",
                "annotations_sha256": hashlib.sha256(annotations.read_bytes()).hexdigest(),
                "images": images,
            }
        ),
        encoding="utf-8",
    )
    contract: Registration = {
        "split_version": "v1",
        "annotations_sha256": hashlib.sha256(annotations.read_bytes()).hexdigest(),
        "split_sha256": hashlib.sha256(bundle.read_bytes()).hexdigest(),
        "sample_sha256": "0" * 64,
    }
    monkeypatch.setattr("prepare.registration", lambda: contract)
    monkeypatch.setattr(
        sys, "argv", ["prepare.py", "verify", str(annotations), "--split", str(bundle)]
    )
    if mutation == "none":
        main()
    else:
        with pytest.raises(ValueError):
            main()


def test_voc_interpolation_and_strict_iou() -> None:
    box = (0.0, 0.0, 10.0, 10.0)
    truth = {"a": [box], "b": [box]}
    assert average_precision(
        [
            ("a", 0.9, (0.0, 0.0, 4.0, 10.0)),
            ("a", 0.8, box),
            ("a", 0.7, box),
            ("b", 0.6, box),
        ],
        truth,
    ) == pytest.approx(0.5)


def test_annotation_truth_and_macro_average() -> None:
    box = {"x_min": "0", "y_min": "0", "x_max": "5", "y_max": "5"}
    annotations = [
        {"image_id": str(label), "class_id": str(label), "rad_id": "reader", **box}
        for label in range(14)
    ]
    annotations.extend(
        [
            {**annotations[0], "rad_id": "another-reader"},
            {"image_id": "0", "class_id": "14", "rad_id": "reader"},
            {"image_id": "normal", "class_id": "14", "rad_id": "reader"},
        ]
    )
    truth = annotation_truth(annotations)
    assert truth[0] == {"0": [(0.0, 0.0, 5.0, 5.0)]}
    assert truth[14] == {"normal": [(0.0, 0.0, 1.0, 1.0)]}
    assert mean_average_precision(
        {0: [("0", 0.9, (0.0, 0.0, 5.0, 5.0))]},
        truth,
        dimensions={key: (5, 5) for key in [*(str(i) for i in range(14)), "normal"]},
    ) == pytest.approx(1 / 15)


def test_prepare_reads_dicom_and_keeps_exact_duplicates_together(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    annotations = tmp_path / "train.csv"
    annotations.write_text(
        "image_id,rad_id,class_id\n" + "".join(f"{i},reader,14\n" for i in range(10)),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "prepare.registration",
        lambda: {
            "split_version": "v1",
            "annotations_sha256": hashlib.sha256(annotations.read_bytes()).hexdigest(),
            "sample_sha256": "0" * 64,
        },
    )
    archive_path = tmp_path / "images.zip"
    with ZipFile(archive_path, "w") as archive:
        for i in range(10):
            path = tmp_path / f"{i}.dicom"
            meta = FileMetaDataset()
            meta.TransferSyntaxUID = ExplicitVRLittleEndian
            image = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
            image.PatientID = str(i)
            image.Rows = 1
            image.Columns = 2
            image.SamplesPerPixel = 1
            image.PhotometricInterpretation = "MONOCHROME2"
            image.BitsAllocated = 8
            image.BitsStored = 8
            image.HighBit = 7
            image.PixelRepresentation = 0
            image.PixelData = bytes([i // 2, 1])
            image.save_as(path)
            archive.write(path, f"train/{path.name}")
    split = tmp_path / "split.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare.py",
            "prepare",
            str(annotations),
            "--archive",
            str(archive_path),
            "--split",
            str(split),
        ],
    )
    main()
    serial_bytes = split.read_bytes()
    parallel = tmp_path / "parallel.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare.py",
            "prepare",
            str(annotations),
            "--archive",
            str(archive_path),
            "--split",
            str(parallel),
            "--workers",
            "2",
        ],
    )
    main()
    assert parallel.read_bytes() == serial_bytes
    bundle = json.loads(serial_bytes)
    images = bundle["images"]
    assert bundle["eda"]["pixel_duplicate_images"] == 5
    assert bundle["eda"]["distinct_patient_ids"] == 10
    assert len({item["partition"] for item in images.values()}) == 4
    for i in range(0, 10, 2):
        assert images[str(i)]["partition"] == images[str(i + 1)]["partition"]
