import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import data
import numpy as np
import pytest
import run
import torch
from data import decode, dice, encode, group_folds, vehicle, write_masks
from model import probabilities, restore
from run import fill_small_holes, validate_submission
from torch import nn

from kumite.provenance import file_sha256, files_sha256


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    generation = "a" * 32
    root = tmp_path / generation
    root.mkdir()
    ids = ["a_01.jpg", "a_02.jpg", "b_01.jpg", "c_01.jpg"]
    hashes = list("abcd")
    folds, groups = group_folds(ids, hashes)
    monkeypatch.setattr(run, "CACHE", tmp_path)
    monkeypatch.setattr(run, "SIZES", ((2, 3), (4, 6)))
    monkeypatch.setattr(run, "labels", lambda: dict.fromkeys(ids, "1 1"))
    monkeypatch.setattr(run, "train_hash", lambda: "raw")
    monkeypatch.setattr(data, "SIZES", run.SIZES)
    config = data.preprocessing()
    for i, shape in enumerate(run.SIZES):
        np.save(run.cache_path(root, i, "rgb"), np.zeros((4, *shape, 3), dtype=np.uint8))
        np.save(run.cache_path(root, i, "mask"), np.zeros((4, *shape), dtype=np.uint8))
    paths = tuple(run.cache_path(root, i, k) for i in range(2) for k in ("rgb", "mask"))
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "generation": generation,
                "image_hashes": hashes,
                "preprocessing": config,
                "ids": ids,
                "folds": folds.tolist(),
                "groups": groups.tolist(),
                "inputs": "raw",
                "cache": files_sha256(paths),
            }
        ),
        encoding="utf-8",
    )
    return root


@pytest.mark.parametrize("damage", ["bytes", "preprocessing", "folds", "dtype", "shared-rle"])
def test_cache_rejects_inconsistent_generation(
    cache: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    monkeypatch.setattr(data, "SIZES", run.SIZES)
    training = run.load_training()
    array = run.cache_path(cache, 0, "mask")
    manifest = cache.parent / "manifest.json"
    if damage == "bytes":
        with array.open("ab") as stream:
            stream.write(b"changed")
        with pytest.raises(ValueError, match="キャッシュ"):
            training.check()
    if damage == "dtype":
        np.save(array, np.zeros((4, 2, 3), dtype=np.float32))
    if damage == "preprocessing":
        monkeypatch.setattr(run, "preprocessing", lambda: {"version": 2})
    if damage == "shared-rle":
        monkeypatch.setattr(
            data,
            "file_sha256",
            lambda path: "changed" if path.name == "rle.py" else file_sha256(path),
        )
    if damage == "folds":
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        payload["folds"][1] = (payload["folds"][0] + 1) % 3
        manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        run.load_training()


@pytest.mark.parametrize("damage", ["checkpoint", "shape", "loss", "trial"])
def test_checkpoint_dependency_rejects_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    training = run.Training(
        {}, np.array([]), np.array([]), "data", "split", tmp_path, "raw", "cache"
    )
    expected = {"shape": [384, 576], "objective": "E00"}
    actual = expected.copy()
    if damage == "shape":
        actual["shape"] = [512, 768]
    if damage == "loss":
        actual["objective"] = "E03"
    trial = "E03" if damage == "trial" else "E00"
    record = SimpleNamespace(
        params={"training_fingerprint": actual, "trial": trial},
        data_hash="data",
        split_hash="split",
    )
    store = run.RunStore(tmp_path)
    monkeypatch.setattr(run.RunStore, "record", lambda *_: record)
    monkeypatch.setattr(run, "training_fingerprint", lambda *_: expected)
    folder = store.runs_dir / "parent"
    folder.mkdir(parents=True)
    for name in run.CHECKPOINTS:
        (folder / name).write_bytes(b"original")
    record.artifacts = {name: file_sha256(folder / name) for name in run.CHECKPOINTS}
    if damage == "checkpoint":
        (folder / run.CHECKPOINTS[0]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="ハッシュ" if damage == "checkpoint" else "基準重み"):
        run.model_dependencies(store, training, "parent", "E01")


def test_shared_unet_changes_training_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    training = run.Training(
        {}, np.array([]), np.array([]), "data", "split", tmp_path, "raw", "cache"
    )
    old = run.training_fingerprint(training, "E00")
    assert run.UNet.__module__ == "kumite.unet"
    assert old == run.training_fingerprint(training, "E01")

    class ChangedUNet(run.UNet):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return super().forward(x) + 1

    monkeypatch.setattr(run, "UNet", ChangedUNet)
    assert run.training_fingerprint(training, "E00")["source"] != old["source"]


def test_bad_oof_and_test_zip_ids(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    training = run.Training(
        {"a.jpg": ""}, np.array([0]), np.array([0]), "data", "split", tmp_path, "raw", "cache"
    )
    with pytest.raises(ValueError, match="画像"):
        training.mask_scores({})
    archive = tmp_path / "test.zip"
    with ZipFile(archive, "w") as stream:
        stream.writestr("test/b.jpg", b"")
    monkeypatch.setattr(run, "test_inputs", lambda: (archive, tmp_path / "sample.zip"))
    with pytest.raises(ValueError, match="画像集合"):
        run.make_submission(tmp_path / "submit.csv", ["a.jpg"], [], "E00", torch.device("cpu"))


@pytest.mark.parametrize("value", [torch.nan, torch.inf, -torch.inf])
def test_rejects_nonfinite_logits_and_probabilities(value: float) -> None:
    tensor = torch.full((1, 1, 2, 2), value)
    with pytest.raises(ValueError, match="非有限"):
        probabilities(nn.Identity(), tensor, flip=False)
    with pytest.raises(ValueError, match="非有限"):
        restore(tensor, (2, 2))


def test_interval_dice_against_dense_masks() -> None:
    rng = np.random.default_rng(42)
    pairs = list(rng.random((100, 2, 7, 9)) > 0.4)
    pairs += [np.zeros((2, 7, 9), dtype=bool), np.ones((2, 7, 9), dtype=bool)]
    for actual, pred in pairs:
        mass = actual.sum() + pred.sum()
        expected = 2 * np.count_nonzero(actual & pred) / mass if mass else 1
        assert dice(encode(actual), encode(pred), actual.size) == expected
    assert dice("1 1 2 2", "1 3", 3) == 1
    for invalid in ("1", "1 2 2 2"):
        with pytest.raises(ValueError):
            dice(invalid, "", 4)


def test_native_rle_order_and_edges() -> None:
    mask = np.array([[1, 0, 1], [0, 0, 1]], dtype=bool)
    assert encode(mask) == "1 1 3 1 6 1"
    np.testing.assert_array_equal(decode(encode(mask), (2, 3)), mask)
    assert dice("", "", 6) == 1
    assert dice("1 3", "2 3", 6) == pytest.approx(2 / 3)


def test_vehicle_and_duplicate_grouping() -> None:
    ids = ["a_01.jpg", "a_02.jpg", "b_01.jpg", "c_01.jpg", "d_01.jpg"]
    folds, groups = group_folds(ids, ["1", "2", "2", "3", "4"])
    assert len(set(groups[:3])) == 1 and len(set(folds[:3])) == 1
    assert vehicle(ids[0]) == vehicle(ids[1]) == "a"
    assert len(set(folds)) == 3


def test_flip_and_native_restoration() -> None:
    image = torch.tensor([[[[-2.0, 2.0]]]])
    position = torch.tensor([[[[1.0, -1.0]]]])

    class Model(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + position

    actual = probabilities(Model(), image, flip=True)
    expected = ((image + position).sigmoid() + (image - position).sigmoid()) / 2
    torch.testing.assert_close(actual, expected)
    assert restore(actual, (3, 4))[0, 0].tolist() == [[False, False, True, True]] * 3


def test_submission_rejects_id_order_and_out_of_range(tmp_path: Path) -> None:
    out = tmp_path / "submission.csv"
    write_masks(out, {"a.jpg": "1 1", "b.jpg": ""})
    validate_submission(out, ["a.jpg", "b.jpg"])
    with pytest.raises(ValueError, match="行順"):
        validate_submission(out, ["b.jpg", "a.jpg"])
    write_masks(out, {"a.jpg": "2455040 2", "b.jpg": ""})
    with pytest.raises(ValueError, match="範囲"):
        validate_submission(out, ["a.jpg", "b.jpg"])


def test_hole_fill_preserves_external_background_and_large_holes() -> None:
    mask = np.ones((32, 40), dtype=bool)
    mask[1:25, 1:25] = False
    mask[:5, 28] = False
    mask[28, 29] = False
    expected = mask.copy()
    expected[28, 29] = True
    np.testing.assert_array_equal(fill_small_holes(mask), expected)
