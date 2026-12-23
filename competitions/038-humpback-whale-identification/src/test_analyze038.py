"""分析の部品のテスト（学習はしない）。"""

from __future__ import annotations

import analyze
import numpy as np
import pytest


def test_subsample_reaches_share() -> None:
    truth = np.r_[np.arange(700) % 9, np.full(300, 9)]
    for share in (0.2, 0.3, 0.4, 0.9):
        rows = analyze.subsample(truth, 9, share, np.random.default_rng(0))
        assert (truth[rows] == 9).mean() == pytest.approx(share, abs=0.005)
        assert len(np.unique(rows)) == len(rows)


def test_thin_gallery_keeps_every_id() -> None:
    label = np.repeat(np.arange(20), np.arange(1, 21))
    rows = np.arange(len(label))
    thin = analyze.thin_gallery(rows, label, 0.5, 0)
    assert len(thin) == round(len(label) * 0.5)
    assert set(label[thin]) == set(range(20))
    assert len(analyze.thin_gallery(rows, label, 0.01, 0)) == 20


def test_bootstrap_units_do_not_merge_unknowns() -> None:
    label, group = np.array([0, 0, 1, 2, 2, 2]), np.array([0, 1, 2, 3, 4, 4])
    unit = analyze.bootstrap_units(label, group, 2)
    assert unit[0] == unit[1] != unit[2]
    assert len({unit[3], unit[4]}) == 2 and unit[4] == unit[5]
    assert not set(unit[:3]) & set(unit[3:])


def test_compare_sign_means_improvement() -> None:
    base, other = np.zeros(50), np.full(50, 0.1)
    out = analyze.compare(base, other, np.arange(50))
    assert out["diff"] == pytest.approx(0.1)
