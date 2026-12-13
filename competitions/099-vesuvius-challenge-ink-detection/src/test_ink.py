import numpy as np
import pytest
from ink import encode_prediction, score, stitch, tile_windows


def test_score_and_rle_exclude_pixels_outside_mask():
    valid = np.array([[True, True, False], [True, True, True]])
    truth = np.array([[True, False, True], [False, False, True]])
    probability = np.array([[0.5, 0.2, 1.0], [0.7, 0.2, 0.1]])
    assert score(probability, truth, valid) == 0.5
    assert encode_prediction(probability, valid) == "1 1 4 1"


def test_stitch_averages_overlap_and_crops_edge():
    valid = np.ones((2, 3), dtype=bool)
    left = ((0, 0, 2, 2), np.full((2, 2), 0.25))
    right = ((0, 1, 2, 3), np.full((2, 2), 0.75))
    expected = np.array([[0.25, 0.5, 0.75], [0.25, 0.5, 0.75]])
    np.testing.assert_array_equal(stitch(valid, [left, right], size=2, stride=1), expected)
    with pytest.raises(ValueError, match="未被覆"):
        stitch(valid, [left], size=2, stride=1)
    with pytest.raises(ValueError, match="座標"):
        stitch(valid, [left, left, right], size=2, stride=1)
    with pytest.raises(ValueError, match="非有限"):
        stitch(valid, [left, (right[0], np.full((2, 2), np.nan))], size=2, stride=1)


def test_stitch_supports_fragments_smaller_than_tile():
    valid = np.array([[True, False]])
    result = stitch(valid, [((0, 0, 1, 2), np.array([[0.75, 0.5]]))])
    np.testing.assert_array_equal(result, [[0.75, 0.0]])


def test_stitch_rejects_missing_central_tile_even_if_all_pixels_are_covered():
    valid = np.ones((5, 5), dtype=bool)
    center = (1, 1, 4, 4)
    coverage = np.zeros_like(valid)
    tiles = []
    for y, x, bottom, right in tile_windows(valid.shape, size=3, stride=1):
        window = (y, x, bottom, right)
        if window != center:
            coverage[y:bottom, x:right] = True
            tiles.append((window, np.full((bottom - y, right - x), 0.5)))
    assert coverage.all()
    with pytest.raises(ValueError, match="期待タイルが欠落"):
        stitch(valid, tiles, size=3, stride=1)
    tiles.append((center, np.full((3, 3), 0.5)))
    np.testing.assert_array_equal(stitch(valid, tiles, size=3, stride=1), np.full((5, 5), 0.5))


def test_score_rejects_empty_valid_region():
    empty = np.zeros((2, 2), dtype=bool)
    with pytest.raises(ValueError, match="有効領域が空"):
        score(np.zeros((2, 2)), empty, empty)


def test_encode_prediction_rejects_empty_valid_region():
    with pytest.raises(ValueError, match="有効領域が空"):
        encode_prediction(np.zeros((2, 2)), np.zeros((2, 2), dtype=bool))
