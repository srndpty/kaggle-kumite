"""選定外の比較と、学習行だけから作る定数対照。"""

from dataclasses import replace

import numpy as np
import pytest
from analysis import diagnostics, effects, paired
from test_design import toy


def test_d00_and_range() -> None:
    rows = toy()
    assert rows.labels is not None
    y = rows.labels.copy()
    y[:10] = 1
    angles = rows.angles.copy()
    angles[:2] = [20, 50]
    prior, masks = diagnostics(replace(rows, labels=y, angles=angles), np.repeat([0, 1], [10, 30]))
    np.testing.assert_array_equal(prior[:10], 0.5)
    np.testing.assert_array_equal(prior[10:], 1.0)
    np.testing.assert_array_equal(np.flatnonzero(masks["outside"]), [0, 1])
    assert not np.any(masks["observed_0"] & masks["observed_1"])
    np.testing.assert_array_equal(masks["observed_0"] | masks["observed_1"], masks["observed"])


def test_contrasts() -> None:
    e = effects([0.6, 0.5, 0.4, 0.2])
    assert e["interaction"] == pytest.approx(-0.1)
    assert e["mean_diff"] == pytest.approx(-0.15)
    assert e["mean_angle"] == pytest.approx(-0.25)
    y = np.array([1, 0, 1])
    p = np.array([0.4, 0.5, 0.6])
    assert paired(y, p, p, np.array([0, 1, 1])) == [0.0, 0.0]
