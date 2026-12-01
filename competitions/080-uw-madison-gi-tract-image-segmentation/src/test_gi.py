"""分割とマスク採点の契約を合成データで検証する。"""

import subprocess
import sys
from dataclasses import asdict, replace
from hashlib import sha256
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
from gi_model import Settings, UNet, input_image, loss, probabilities
from PIL import Image
from train import P6_BASE, dataset, require_parent, source, validate_trial

from kumite.experiments import ExperimentRecord
from kumite.quality_gates import SelectionPlan, selection_plan_hash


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


def test_isolated_gate_respects_region_patient_and_visit() -> None:
    center = Slice(Path("unused"), "case1", "case1_day1", 1, 2, 3)
    same_visit = replace(center, number=2)
    other_visit = replace(same_visit, visit="case1_day2")
    other_patient = replace(same_visit, patient="case2", visit="case2_day1")
    scans = {scan.key: scan for scan in (center, same_visit, other_visit, other_patient)}
    masks = {
        (center.key, "stomach"): "1 1",
        (same_visit.key, "large_bowel"): "1 1",
        (other_visit.key, "stomach"): "1 1",
        (other_patient.key, "stomach"): "1 1",
    }
    assert suppress_isolated_masks(masks, scans)[center.key, "stomach"] == ""
    masks[same_visit.key, "stomach"] = "2 1"
    gated = suppress_isolated_masks(masks, scans)
    assert gated[center.key, "stomach"] == "1 1"
    assert gated[same_visit.key, "stomach"] == "2 1"


def test_rle_and_distances() -> None:
    mask = decode_rle("1 2 5 1", 2, 3)
    expected = np.array([[True, True, False], [False, True, False]])
    np.testing.assert_array_equal(mask, expected)
    assert encode_rle(expected) == "1 2 5 1"
    with pytest.raises(ValueError):
        decode_rle("1 3 2 1", 2, 3)
    empty = np.zeros_like(mask)
    assert dice(empty, empty) == 0
    assert dice(mask, mask) == 1
    assert hausdorff_score(mask[None], mask[None]) == 1
    assert hausdorff_score(mask[None], empty[None]) == 0
    assert hausdorff_score(empty[None], empty[None]) == 1
    assert 0 < hausdorff_score(mask[None], np.roll(mask, 1, axis=1)[None]) < 1


def test_hausdorff_anisotropic_crop() -> None:
    truth = np.zeros((4, 5, 9), dtype=bool)
    prediction = np.zeros_like(truth)
    truth[1, 1, 1] = True
    prediction[2, 3, 5] = True
    distance = np.linalg.norm([1 / 3, 2 / 4, 4 / 8])
    assert hausdorff_score(truth, prediction) == pytest.approx(1 - distance / np.sqrt(3))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_logits(value: float) -> None:
    logits = torch.full((1, 3, 2, 2), value)
    with pytest.raises(ValueError, match="logits"):
        probabilities(logits)
    with pytest.raises(ValueError, match="logits"):
        loss(logits, torch.zeros_like(logits), Settings())


@pytest.mark.parametrize("changed", ["csv", "center", "neighbor"])
def test_replaced_input_is_rejected(tmp_path: Path, changed: str) -> None:
    import json

    scans = {}
    hashes = {}
    for patient in range(4):
        for number in (1, 2):
            case = f"case{patient}"
            visit = f"{case}_day1"
            path = tmp_path / f"train/{case}/{visit}/scans/slice_{number:04d}_3_2_1.0_1.0.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.full((2, 3), patient * 2 + number, dtype=np.uint16)).save(path)
            scan = Slice(path, case, visit, number, 2, 3)
            scans[scan.key] = scan
            hashes[scan.key] = sha256(path.read_bytes()).hexdigest()
    csv_path = tmp_path / "train.csv"
    csv_path.write_text(
        "id,class,segmentation\n"
        + "".join(f"{key},{region},1 1\n" for key in scans for region in CLASSES),
        encoding="utf-8",
    )
    manifest = tmp_path / "split.json"
    manifest.write_text(
        json.dumps(
            {
                "split_version": "v1",
                "labels_sha256": sha256(csv_path.read_bytes()).hexdigest(),
                "image_sha256": hashes,
                "folds": split_patients(scans, hashes),
            }
        ),
        encoding="utf-8",
    )
    dataset(tmp_path, manifest)
    if changed == "csv":
        csv_path.write_bytes(csv_path.read_bytes().replace(b"1 1", b"2 1"))
        with pytest.raises(ValueError, match="SHA-256"):
            dataset(tmp_path, manifest)
        return
    center = scans["case0_day1_slice_0001"]
    key = center.key if changed == "center" else "case0_day1_slice_0002"
    Image.fromarray(np.zeros((2, 3), dtype=np.uint16)).save(scans[key].path)
    with pytest.raises(ValueError, match="SHA-256"):
        input_image(center, scans, Settings(size=16, context=True), hashes)


def test_trial_and_parent_contract() -> None:
    plan = SelectionPlan(("S00-r2", "S01-r2"), 0.001)
    with pytest.raises(ValueError, match="trial"):
        validate_trial("E02", "E00", SelectionPlan(("E00", "E01", "E02", "E03")), "")
    with pytest.raises(ValueError, match="S00"):
        validate_trial("S01", "S01-r2", plan, "S00")
    contract: dict[str, object] = {"manifest": "frozen"}
    record = ExperimentRecord(
        competition_id="080",
        run_id="S00-r2",
        metric="local",
        greater_is_better=True,
        data_version="v1",
        data_hash="data",
        split_version="v1",
        split_hash="split",
        seed=80,
        hypothesis="S00",
        changed_one_thing="S00",
        model="UNet",
        params={**asdict(P6_BASE), "training_contract": contract},
        fold_scores=[1],
        oof_score=1,
        code_version="test",
    )
    evidence: dict[str, object] = {
        "source": source(P6_BASE).snapshot(),
        "plan_hash": selection_plan_hash(plan),
    }
    require_parent(record, evidence, plan, contract)
    with pytest.raises(ValueError, match="学習契約"):
        require_parent(replace(record, hypothesis="E00"), evidence, plan, contract)
    for bad in ({"source": "different"}, {"plan_hash": "different"}):
        with pytest.raises(ValueError, match="学習契約"):
            require_parent(record, {**evidence, **bad}, plan, contract)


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


@pytest.mark.parametrize("mode", ["valid", "isolated", "corrupt", "missing", "empty_template"])
def test_final_notebook_on_small_input(tmp_path: Path, mode: str) -> None:
    input_root = tmp_path / "input"
    model_dir = input_root / "test-weights"
    model_dir.mkdir(parents=True)
    network = UNet()
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.zero_()
        assert network.output.bias is not None
        network.output.bias.copy_(torch.tensor([1.0, -1.0, -1.0]))
    for name in CHECKPOINTS:
        torch.save(network.state_dict(), model_dir / name)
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
        notebook_source(
            model_dir, Settings(size=16, suppress_isolated=mode == "isolated"), model_dir.name
        )
        .replace("'/kaggle/input'", repr(str(input_root)))
        .replace("'/kaggle/working/submission.csv'", repr(str(output)))
    )
    script = tmp_path / "submission.py"
    script.write_text(source, encoding="utf-8")
    if mode == "corrupt":
        (model_dir / CHECKPOINTS[0]).write_bytes(b"changed")
    elif mode == "missing":
        (model_dir / CHECKPOINTS[0]).unlink()
    elif mode == "empty_template":
        (data / "sample_submission.csv").write_text("id,class,predicted\n", encoding="utf-8")
    result = subprocess.run([sys.executable, str(script)], capture_output=True)
    if mode in ("valid", "isolated"):
        assert result.returncode == 0, result.stderr
        assert output.read_text().splitlines()[1:] == [
            row + ("1 12" if mode == "valid" and row.endswith(",large_bowel,") else "")
            for row in rows
        ]
    else:
        messages = {
            "corrupt": b"SHA-256 mismatch",
            "missing": b"Missing, ambiguous",
            "empty_template": b"Empty submission template",
        }
        assert result.returncode != 0 and messages[mode] in result.stderr
