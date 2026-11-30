"""分割とマスク採点の契約を合成データで検証する。"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from export import CHECKPOINTS, SLUG, notebook_source
from gi_data import (
    CLASSES,
    Slice,
    decode_rle,
    encode_rle,
    neighbors,
    split_patients,
    suppress_isolated_masks,
)
from gi_metric import PatientScore, assess_masks, dice, hausdorff_score
from gi_model import Settings, UNet
from PIL import Image


def test_patient_split_and_neighbors() -> None:
    images = [
        Slice(Path("unused"), f"case{patient}", f"case{patient}_day{day}", number, 2, 3)
        for patient in range(6)
        for day in (1, 2)
        for number in (1, 2, 4)
    ]
    scans = {image.key: image for image in images}
    hashes = {image.key: image.key for image in images}
    hashes[images[6].key] = hashes[images[0].key]
    folds = split_patients(scans, hashes)
    assert folds[images[0].key] == folds[images[6].key]
    for image in images:
        assert len({folds[item.key] for item in images if item.patient == image.patient}) == 1
    assert neighbors(images[0], scans) == (images[0], images[0], images[1])
    assert neighbors(images[2], scans) == (images[2], images[2], images[2])
    masks = {(item.key, "stomach"): "1 1" for item in images}
    gated = suppress_isolated_masks(masks, scans)
    assert gated[images[0].key, "stomach"] == "1 1"
    assert gated[images[2].key, "stomach"] == ""


def test_rle_and_distances() -> None:
    mask = decode_rle("1 2 5 1", 2, 3)
    assert encode_rle(mask) == "1 2 5 1"
    with pytest.raises(ValueError):
        decode_rle("1 3 2 1", 2, 3)
    empty = np.zeros_like(mask)
    assert dice(empty, empty) == 0
    assert dice(mask, mask) == 1
    assert hausdorff_score(mask[None], mask[None]) == 1
    assert hausdorff_score(mask[None], empty[None]) == 0
    assert 0 < hausdorff_score(mask[None], np.roll(mask, 1, axis=1)[None]) < 1


def test_oof_requires_every_key_exactly_once() -> None:
    images = [Slice(Path("unused"), f"case{i}", f"case{i}_day1", 1, 2, 3) for i in range(4)]
    scans = {image.key: image for image in images}
    folds = {image.key: fold for fold, image in enumerate(images)}
    labels = {(image.key, region): "1 1" for image in images for region in CLASSES}
    rows: list[dict[str, object]] = [
        {"id": image.key, "fold": fold, "masks": ["1 1"] * 3} for fold, image in enumerate(images)
    ]
    patients: dict[str, PatientScore] = {}
    assert assess_masks(scans, folds, labels, rows, patients) == ([1, 1, 1, 1], 1)
    assert patients == {image.patient: PatientScore(3, 3, 3, 3) for image in images}
    with pytest.raises(ValueError):
        assess_masks(scans, folds, labels, rows[:-1])
    with pytest.raises(ValueError):
        assess_masks(scans, folds, labels, [rows[0], *rows[:-1]])


def test_final_notebook_on_small_input(tmp_path: Path) -> None:
    input_root = tmp_path / "input"
    model_dir = input_root / "test-weights"
    model_dir.mkdir(parents=True)
    for name in CHECKPOINTS:
        torch.save(UNet().state_dict(), model_dir / name)
    data = input_root / SLUG
    scans = data / "test/case1/case1_day1/scans"
    scans.mkdir(parents=True)
    Image.fromarray(np.ones((3, 4), dtype=np.uint16)).save(scans / "slice_0001_4_3_1.50_1.50.png")
    rows = [f"case1_day1_slice_0001,{region}," for region in reversed(CLASSES)]
    (data / "sample_submission.csv").write_text(
        "\n".join(["id,class,predicted", *rows]), encoding="utf-8"
    )
    output = tmp_path / "submission.csv"
    source = (
        notebook_source(model_dir, Settings(size=16), model_dir.name)
        .replace("'/kaggle/input'", repr(str(input_root)))
        .replace("'/kaggle/working/submission.csv'", repr(str(output)))
    )
    script = tmp_path / "submission.py"
    script.write_text(source, encoding="utf-8")
    subprocess.run([sys.executable, str(script)], check=True)
    assert ["".join(line.split(",")[:2]) for line in output.read_text().splitlines()[1:]] == [
        "".join(row.split(",")[:2]) for row in rows
    ]
