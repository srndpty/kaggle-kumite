from pathlib import Path

import numpy as np
import pytest
import torch
from masks import components, decode, encode, f2, instances, ious, matches
from model import model_probability, restore
from prepare import select_groups
from run import read_predictions, write_predictions
from separate import split_touching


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
    network = torch.nn.Identity()
    assert restore(x, (8, 12)).shape == (1, 1, 8, 12)
    torch.testing.assert_close(
        model_probability(network, x, True), model_probability(network, x, False)
    )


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
