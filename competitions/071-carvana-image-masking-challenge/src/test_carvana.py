from pathlib import Path

import numpy as np
import pytest
import torch
from data import decode, dice, encode, group_folds, vehicle, write_masks
from model import probabilities, restore
from run import fill_small_holes, validate_submission
from torch import nn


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
