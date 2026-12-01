"""撮影範囲、Global Dice、提出 Notebook の契約を検証する。"""

import json
import subprocess
import sys
from dataclasses import asdict, replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import cast
from zipfile import ZipFile

import numpy as np
import pytest
import torch
from audit import Metadata, build, footprint, nearby, overlap
from contrail_data import BANDS, HARD, SIZE, VOTES, band_frames, checked_bytes, features, label
from contrail_model import Settings, UNet, finite
from export import SLUG, notebook_source, template_keys, write_submission
from extract import extract
from reference_audit import check, dense_bounds
from thresholds import check_masks, histogram_scores
from train import WEIGHTS, Tiles, contract_assessor, global_dice, load_manifest, saved_counts

from kumite.experiments import ExperimentRecord


def npy(value: np.ndarray) -> bytes:
    buffer = BytesIO()
    np.save(buffer, value)
    return buffer.getvalue()


def test_scene_overlap_uses_time_and_area() -> None:
    box = (0.0, 0.0, 1.0, 1.0)
    assert overlap(box, (0.5, 0.25, 2.0, 1.5))
    assert not overlap(box, (1.0, 0.0, 2.0, 1.0))
    assert list(nearby(7200, {3000: [("overlap", box)], 2400: [("too early", box)]})) == [
        ("overlap", box)
    ]


def test_context_preserves_order_and_baseline_repeats_target() -> None:
    raw = np.broadcast_to(np.arange(8, dtype=np.float32), (SIZE, SIZE, 8))
    stack = np.stack([band_frames(npy(raw)) + i * 10 for i in range(3)], axis=-1)
    norm = [[0.0] * 3, [1.0] * 3]
    np.testing.assert_array_equal(
        features(stack, norm, context=True, differences=False)[:, 0, 0],
        [3, 13, 23, 4, 14, 24, 5, 15, 25],
    )
    np.testing.assert_array_equal(
        features(stack, norm, context=False, differences=False)[:, 0, 0], [4, 14, 24] * 3
    )
    votes = np.zeros((SIZE, SIZE, 1, 4), dtype=np.uint8)
    votes[0, 0, 0, :3] = 1
    assert label(npy(votes), soft=True)[0, 0] == 0.75


def test_cross_projection_and_transitive_scene_audit(tmp_path: Path) -> None:
    def row(key: str, time: int, left: float) -> Metadata:
        return {
            "record_id": key,
            "timestamp": time,
            "projection_wkt": "EPSG:4326",
            "col_min": left + 0.5 / SIZE,
            "row_min": 1 - 0.5 / SIZE,
            "col_size": 1 / SIZE,
            "row_size": -1 / SIZE,
        }

    a = row("a", 6000, 0)
    projected: Metadata = {
        **row("shared", 10200, 0),
        "projection_wkt": "EPSG:3857",
        "col_min": 500,
        "row_min": 100500,
        "col_size": 400,
        "row_size": -400,
    }
    assert footprint(a) == (0, 0, 1, 1)
    np.testing.assert_allclose(footprint(projected), dense_bounds(projected))
    assert overlap(footprint(a), footprint(projected))
    rows = {
        "validation": [a, row("b", 6000, 0.75), row("c", 6000, 1.5)],
        "train": [projected, row("rounded", 10201, 0), row("late", 10800, 0)],
    }
    for split, entries in rows.items():
        (tmp_path / f"{split}_metadata.json").write_text(json.dumps(entries), encoding="utf-8")
        for index, entry in enumerate(entries):
            path = tmp_path / split / entry["record_id"]
            path.mkdir(parents=True)
            raw = np.broadcast_to(np.arange(8, dtype=np.float32), (SIZE, SIZE, 8))
            for i, file in enumerate(BANDS):
                (path / file).write_bytes(
                    npy(raw * (i + 1) + (10 if split == "train" else 0) + index)
                )
            (path / HARD).write_bytes(npy(np.zeros((SIZE, SIZE, 1), dtype=np.uint8)))
    manifest = build(tmp_path)
    assert manifest["overlap_ids"] == ["rounded", "shared"]
    assert set(cast(dict, manifest["train"])) == {"late"}
    assert len(set(cast(dict, manifest["validation_groups"]).values())) == 1
    reference = check(tmp_path, manifest)
    assert reference["reference_with_nearest_slot_diff"] == []
    assert reference["groups_match"]
    path = tmp_path / "manifest.json"
    command = [
        sys.executable,
        str(Path(__file__).with_name("reference_audit.py")),
        str(tmp_path),
        str(path),
    ]
    for changes, expected in (
        ({}, 0),
        ({"overlap_ids": ["shared"]}, 1),
        ({"train": {}}, 1),
        ({"validation_groups": {"a": "a", "b": "b", "c": "c"}}, 1),
    ):
        path.write_text(json.dumps({**manifest, **changes}), encoding="utf-8")
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        assert completed.returncode == expected, completed.stderr
        assert json.loads(completed.stdout)["passed"] is (expected == 0)


def test_threshold_histogram_matches_ranked_pixels() -> None:
    values = np.array([0.9, 0.8, 0.6, 0.1])
    positive = np.array([True, False, True, False])
    edges = np.array([0.0, 0.2, 0.5, 0.7, 0.85, 1.0])
    hist = np.stack([np.histogram(values[mask], bins=edges)[0] for mask in (~positive, positive)])
    result = histogram_scores(hist, edges, (0.5,))
    assert result["pr_auc_average_precision_binned"] == pytest.approx((1 + 2 / 3) / 2)
    assert cast(dict, result["thresholds"])["0.5"] == pytest.approx(
        {"precision": 2 / 3, "recall": 1, "dice": 4 / 5, "predicted_rate": 3 / 4}
    )
    packed = np.packbits([[1, 0, 0, 0]], axis=1)
    check_masks(["a"], np.array([[0.9, 0.1, 0.1, 0.1]]), 0.5, packed)
    with pytest.raises(ValueError, match="saved OOF mask: a"):
        check_masks(["a"], np.array([[0.1, 0.9, 0.1, 0.1]]), 0.5, packed)


def test_training_votes_validation_hard_and_band_fingerprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("train.DATA", tmp_path)
    votes = np.zeros((SIZE, SIZE, 1, 4), dtype=np.uint8)
    votes[0, 0, 0, :3] = 1
    votes[0, 1, 0, :2] = 1
    hard = (votes.mean(axis=3) > 0.5).astype(np.uint8)
    payload = {
        **{
            name: npy(np.full((SIZE, SIZE, 8), band, dtype=np.float32))
            for name, band in zip(BANDS, (11, 14, 15), strict=True)
        },
        HARD: npy(hard),
        VOTES: npy(votes),
    }
    config = Settings(differences=True, soft_labels=True)
    fingerprints = {"a": {name: sha256(value).hexdigest() for name, value in payload.items()}}
    for split, expected in (("train", [0.75, 0.5]), ("validation", [1.0, 0.0])):
        path = tmp_path / split / "a"
        path.mkdir(parents=True)
        for name, value in payload.items():
            if split == "train" or name != VOTES:
                (path / name).write_bytes(value)
        tiles = Tiles(split, fingerprints, config, [[0.0] * 3, [1.0] * 3])
        x, y = tiles[0]
        assert x[:, 0, 0].tolist() == [15, 1, 3] * 3
        assert y[0, 0, :2].tolist() == expected
    (tmp_path / "train" / "a" / BANDS[0]).write_bytes(b"wrong")
    with pytest.raises(ValueError, match="SHA-256"):
        Tiles("train", fingerprints, config, [[0.0] * 3, [1.0] * 3])[0]


@pytest.mark.parametrize(
    "stats", [[[0.0] * 3, [1.0, 0.0, 1.0]], [[float("inf")] * 3, [1.0] * 3], [[0.0], [1.0]]]
)
def test_invalid_normalizers(stats: list[list[float]]) -> None:
    with pytest.raises(ValueError, match="normalization"):
        features(np.zeros((SIZE, SIZE, 3, 3)), stats, context=False, differences=False)


def test_feature_overflow() -> None:
    with pytest.raises(ValueError, match="Non-finite"):
        band_frames(npy(np.full((SIZE, SIZE, 8), 1e40)))
    raw = np.full((SIZE, SIZE, 3, 3), np.finfo(np.float32).max, dtype=np.float32)
    with pytest.raises(ValueError, match="normalized"):
        features(raw, [[0.0] * 3, [0.1] * 3], context=False, differences=False)


def test_zip_requires_full_coverage_and_fresh_destination(tmp_path: Path) -> None:
    source = tmp_path / "official.zip"
    destination = tmp_path / "data"
    with ZipFile(source, "w") as archive:
        archive.writestr("train_metadata.json", '[{"record_id": "1"}]')
        archive.writestr("validation_metadata.json", '[{"record_id": "2"}]')
        archive.writestr("sample_submission.csv", "record_id,encoded_pixels\n3,-\n")
        for split, key, files in (
            ("train", "1", (*BANDS, HARD, VOTES)),
            ("validation", "2", (*BANDS, HARD)),
            ("test", "3", BANDS[:-1]),
        ):
            for file in files:
                archive.writestr(f"{split}/{key}/{file}", b"payload")
    with pytest.raises(ValueError, match="coverage differs"):
        extract(source, destination)
    assert not destination.exists()
    with ZipFile(source, "a") as archive:
        archive.writestr(f"test/3/{BANDS[-1]}", b"payload")
    extract(source, destination)
    assert len(json.loads((destination / "extraction.json").read_bytes())["inventory"]) == 15
    with pytest.raises(FileExistsError):
        extract(source, destination)


def test_new_runs_reject_unverified_audit_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("train.DATA", tmp_path)
    monkeypatch.setattr("train.audit_contract", lambda: {"proj": "new"})
    for split in ("train", "validation"):
        (tmp_path / f"{split}_metadata.json").write_bytes(b"[]")
    stats = [[0.0] * 3, [1.0] * 3]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "split_version": "official-v2",
                "metadata": {split: sha256(b"[]").hexdigest() for split in ("train", "validation")},
                "audit": {"proj": "old"},
                "normalization": [stats, stats],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="audit contract"):
        load_manifest(manifest, require_current=True)


@pytest.mark.parametrize("field", ["trial", "model", "plan_fingerprint", "p4_selection"])
def test_qualification_rejects_changed_candidate_contract(field: str) -> None:
    params: dict[str, object] = {
        "trial": "S00",
        "model": asdict(Settings()),
        "plan_fingerprint": "hash",
        "p4_selection": {"winner": "E02"},
    }
    record = ExperimentRecord(
        competition_id="082",
        run_id="S00",
        metric="global-dice",
        greater_is_better=True,
        data_version="official-v2",
        data_hash="data",
        split_version="official-v2",
        split_hash="data",
        seed=82,
        hypothesis="S00",
        changed_one_thing="S00",
        model="UNet",
        params=params,
        fold_scores=[0.1],
        oof_score=0.1,
        code_version="synthetic",
    )
    score = contract_assessor({"split_version": "official-v2"}, "data", {"S00": params})
    with pytest.raises(ValueError, match="contract differs"):
        score(
            lambda _: pytest.fail("Read OOF before checking the plan"),
            replace(record, params={**params, field: "wrong"}),
        )


def test_global_dice_and_oof_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert global_dice(np.array([[2, 1, 1], [1, 9, 0]])) == pytest.approx(6 / 17)
    raw = np.zeros((SIZE, SIZE, 1), dtype=np.uint8)
    raw[0, 0, 0] = 1
    directory = tmp_path / "validation" / "a"
    directory.mkdir(parents=True)
    (directory / HARD).write_bytes(npy(raw))
    monkeypatch.setattr("train.DATA", tmp_path)
    validation = {"a": {HARD: sha256(npy(raw)).hexdigest()}}
    buffer = BytesIO()
    np.savez(buffer, ids=["a"], packed=np.packbits(raw.reshape(1, -1), axis=1))
    np.testing.assert_array_equal(saved_counts(buffer.getvalue(), validation), [[1, 0, 0]])
    with pytest.raises(ValueError, match="coverage"):
        saved_counts(buffer.getvalue(), {"b": validation["a"]})
    (directory / HARD).write_bytes(b"altered")
    with pytest.raises(ValueError, match="SHA-256"):
        saved_counts(buffer.getvalue(), validation)


def test_csv_rle_fortran_and_order(tmp_path: Path) -> None:
    data = tmp_path / "test"
    (data / "b").mkdir(parents=True)
    (data / "a").mkdir()
    sample = tmp_path / "sample_submission.csv"
    sample.write_text("record_id,encoded_pixels\nb,-\na,-\n", encoding="utf-8")
    keys = template_keys(sample)
    mask = np.zeros((SIZE, SIZE), dtype=np.bool_)
    mask[1, 2] = True
    output = tmp_path / "submission.csv"
    write_submission(output, keys, [mask, np.zeros_like(mask)])
    assert output.read_text().splitlines() == ["record_id,encoded_pixels", "b,514 1", "a,-"]
    sample.write_text("record_id,encoded_pixels\nb,-\n", encoding="utf-8")
    with pytest.raises(ValueError, match="coverage"):
        template_keys(sample)


@pytest.mark.parametrize("value", [float("inf"), -float("inf"), float("nan")])
def test_nonfinite_logits_and_fingerprint(value: float, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="logits"):
        finite(torch.tensor([value]), "logits")
    file = tmp_path / "model.pt"
    file.write_bytes(b"altered")
    with pytest.raises(ValueError, match="SHA-256"):
        checked_bytes(file, sha256(b"original").hexdigest())


@pytest.mark.parametrize("condition", ["valid", "missing", "altered"])
def test_notebook_checkpoint_contract(tmp_path: Path, condition: str) -> None:
    root = tmp_path / "input"
    weights = root / "model-082"
    weights.mkdir(parents=True)
    net = UNet()
    with torch.no_grad():
        for parameter in net.parameters():
            parameter.zero_()
        assert net.output.bias is not None
        net.output.bias.fill_(1)
    model_file = weights / WEIGHTS
    torch.save(net.state_dict(), model_file)
    data = root / SLUG
    tile = data / "test" / "a"
    tile.mkdir(parents=True)
    for name in BANDS:
        (tile / name).write_bytes(npy(np.ones((SIZE, SIZE, 8), dtype=np.float32)))
    (data / "sample_submission.csv").write_text("record_id,encoded_pixels\na,-\n", encoding="utf-8")
    output = tmp_path / "submission.csv"
    code = (
        notebook_source(
            weights,
            {"model": asdict(Settings(size=16)), "normalization": [[0] * 3, [1] * 3]},
            weights.name,
            ("preview1", "preview2"),
        )
        .replace("'/kaggle/input'", repr(str(root)))
        .replace("'/kaggle/working/submission.csv'", repr(str(output)))
    )
    script = tmp_path / "notebook.py"
    script.write_text(code, encoding="utf-8")
    if condition == "altered":
        model_file.write_bytes(b"changed")
    elif condition == "missing":
        model_file.unlink()
    result = subprocess.run([sys.executable, str(script)], capture_output=True)
    if condition == "valid":
        assert result.returncode == 0, result.stderr
        assert output.read_text().splitlines()[-1] == "a,1 65536"
    elif condition == "missing":
        assert result.returncode != 0 and b"Missing or ambiguous checkpoint" in result.stderr
    else:
        assert result.returncode != 0 and b"SHA-256 mismatch" in result.stderr
