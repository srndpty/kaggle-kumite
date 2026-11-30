from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import model
import numpy as np
import prepare
import pytest
import run
import torch
from masks import components, decode, encode, f2, instances, ious, matches
from model import model_probability, predict, restore, training_contract
from prepare import select_groups
from run import read_predictions, write_predictions
from separate import split_touching


@pytest.mark.parametrize("mask", [np.array([[0, 1, 2]]), np.ones(3, dtype=bool)])
def test_rle_rejects_non_boolean_or_non_image(mask: np.ndarray) -> None:
    with pytest.raises(ValueError, match="bool"):
        encode(mask)


def test_native_rle_edges_and_overlap() -> None:
    mask = np.zeros((2, 3), dtype=bool)
    mask[0, 0] = mask[1, 0] = mask[1, 2] = True
    assert encode(mask) == "1 2 6 1"
    assert np.array_equal(decode(encode(mask), (2, 3)), mask)
    assert components(mask) == ["1 2", "6 1"]
    assert components(mask, minimum=2) == ["1 2"]
    with pytest.raises(ValueError, match="重複"):
        instances(["1 2", "2 1"], (2, 3))
    with pytest.raises(ValueError):
        decode("6 2", (2, 3))


def test_empty_strict_threshold_and_one_to_one() -> None:
    assert f2(np.empty((0, 0))) == 1
    assert f2(np.empty((1, 0))) == 0
    assert f2(np.empty((0, 1))) == 0
    assert f2(np.array([[0.5]])) == 0
    assert f2(np.array([[0.55]])) == pytest.approx(0.1)
    assert f2(np.array([[1.0], [1.0]])) == pytest.approx(5 / 9)
    assert len(matches(np.array([[0.9, 0.6], [0.7, 0]]), 0.5)[0]) == 2
    overlap = ious(instances(["1 2"]), instances(["2 2"]))
    assert overlap.item() == pytest.approx(1 / 3)


def test_group_split_is_deterministic_and_disjoint() -> None:
    rows = [(f"{i}.jpg", str(i // 2), (i // 2) % 3) for i in range(60)]
    keys, folds = select_groups(rows, 45)
    again, labels = select_groups(rows, 45)
    assert keys == again and np.array_equal(folds, labels)
    seen = dict(zip(keys, folds, strict=True))
    for i in range(0, 60, 2):
        assert seen.get(f"{i}.jpg") == seen.get(f"{i + 1}.jpg")


def test_flip_restores_original_orientation() -> None:
    x = torch.arange(24, dtype=torch.float32).reshape(1, 1, 4, 6) / 24

    class PositionModel(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            bias = torch.linspace(-1, 1, x.shape[-1])
            return x + bias

    network = PositionModel()
    assert restore(x, (8, 12)).shape == (1, 1, 8, 12)
    single = model_probability(network, x, False)
    expected = (restore(network(x).sigmoid()) + restore(network(x.flip(-1)).sigmoid().flip(-1))) / 2
    assert not torch.allclose(expected, single)
    torch.testing.assert_close(model_probability(network, x, True), expected)


@pytest.mark.parametrize("confidence", [None, 0.49, 0.50])
def test_gate_boundary(monkeypatch: pytest.MonkeyPatch, confidence: float | None) -> None:
    monkeypatch.setattr(model, "restore", lambda p: p)

    class Gate(torch.nn.Module):
        def __init__(self, probability: float) -> None:
            super().__init__()
            self.logit = float(torch.logit(torch.tensor(probability)))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.full((len(x), 1), self.logit)

    class Segmentation(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.ones_like(x[:, :1])

    images = np.ones((1, 2, 3, 3), dtype=np.uint8)
    models: list[torch.nn.Module] = [Segmentation()]
    gates: list[torch.nn.Module] = [Gate(confidence)] if confidence is not None else []
    assert predict(models, gates, images, torch.device("cpu")) == (
        [[]] if confidence == 0.49 else [["1 6"]]
    )


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("branch", ["normal", "flip", "gate"])
def test_nonfinite_logits(monkeypatch: pytest.MonkeyPatch, bad: float, branch: str) -> None:
    monkeypatch.setattr(model, "restore", lambda p: p)

    class Network(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            value = bad if branch == "normal" or (branch == "flip" and x[0, 0, 0, 0] > 0) else 0
            return torch.full_like(x[:, :1], value)

    class Gate(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.full((len(x), 1), bad)

    images = np.zeros((1, 2, 3, 3), dtype=np.uint8)
    images[:, :, -1] = 255
    with pytest.raises(ValueError, match="logit"):
        predict(
            [Network()],
            [Gate()] if branch == "gate" else [],
            images,
            torch.device("cpu"),
            flip=branch == "flip",
        )


def test_minimum_area_boundary() -> None:
    mask = np.zeros((3, 32), dtype=bool)
    mask[0, :15] = True
    mask[2, 16:] = True
    assert [m.area for m in instances(components(mask, 16), mask.shape)] == [16]


@pytest.mark.parametrize("damage", ["split", "source", "missing"])
def test_parent_requires_training_contract(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, damage: str
) -> None:
    expected = training_contract("data", "split", torch.device("cpu"), gate=False)
    current = {**expected, damage: "changed"}
    contracts = {} if damage == "missing" else {"segmentation": current}
    record = SimpleNamespace(params={"trial": "E00", "training_contracts": contracts})
    monkeypatch.setattr(run, "verify_cv_run", lambda *_: record)
    with pytest.raises(ValueError, match="学習契約"):
        run.parent_inputs(
            run.RunStore(tmp_path), "E00", run.assessor([], "data"), run.SEG, expected
        )


def test_checkpoint_change_during_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "original"
    source.write_bytes(b"changed")
    path = tmp_path / run.SEG[0]
    monkeypatch.setattr(run.RunStore, "artifact_path", lambda *_: source)
    with pytest.raises(ValueError, match="チェックポイント"):
        run.copy_checkpoint(
            run.RunStore(tmp_path), "E00", path, {f"E00/{path.name}": sha256(b"before").hexdigest()}
        )
    assert not path.exists()


def test_failed_cache_build_keeps_pointer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(prepare, "CACHE", tmp_path)
    pointer = tmp_path / "current"
    pointer.write_text("old", encoding="ascii")

    def fail(staging: Path) -> None:
        (staging / "partial").write_bytes(b"partial")
        raise ValueError("failed")

    monkeypatch.setattr(prepare, "prepare", fail)
    with pytest.raises(ValueError, match="failed"):
        prepare.main()
    assert pointer.read_text(encoding="ascii") == "old"
    assert list(tmp_path.iterdir()) == [pointer]


def test_test_frame_rejects_changed_bytes(tmp_path: Path) -> None:
    path = tmp_path / "test.jpg"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="提出入力"):
        run.read_test_frame(path, sha256(b"before").hexdigest())


def test_submission_empty_multiple_and_missing_id(tmp_path: Path) -> None:
    output = tmp_path / "submission.csv"
    keys = ["a.jpg", "b.jpg"]
    write_predictions(output, keys, [[], ["1 1", "2 1"]])
    assert read_predictions(output, keys) == [[], ["1 1", "2 1"]]
    with pytest.raises(ValueError, match="ID"):
        read_predictions(output, ["a.jpg", "b.jpg", "c.jpg"])
    output.write_text("ImageId,EncodedPixels\na.jpg,1 1\nb.jpg,\na.jpg,2 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="画像順"):
        read_predictions(output, keys)


def test_separation_preserves_union_without_overlap() -> None:
    mask = np.zeros((11, 19), dtype=bool)
    mask[2:9, 1:7] = True
    mask[2:9, 11:17] = True
    mask[5, 7:11] = True
    assert len(components(mask)) == 1
    parts = split_touching(mask)
    assert len(parts) == 2
    instances(parts, mask.shape)
    assert np.array_equal(np.logical_or.reduce([decode(p, mask.shape) for p in parts]), mask)
