"""実行経路の独立性、数値境界、提出順の対照。"""

from pathlib import Path

import experiment
import numpy as np
import pandas as pd
import pytest
import torch
from experiment import config, independent, probabilities
from finalize import read_csv
from inputs import TARGET, Images
from test_design import toy

from kumite.contracts import CheckRecorder


def test_logits() -> None:
    p = probabilities(CheckRecorder(), np.array([0.0, 1.0]), 2)
    np.testing.assert_allclose(p, [0.5, 0.7310585786])
    for bad in (np.inf, -np.inf, np.nan):
        with pytest.raises(ValueError):
            probabilities(CheckRecorder(), np.array([bad]), 1)


def test_fixed_fold(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.set_num_threads(1)
    rows = toy()
    tr, va = np.arange(6), np.arange(6, 9)
    out, stats = independent(rows, tr, va, config("E03"), device="cpu")
    assert out.shape == (3,) and stats["logits"] == stats["perturbed"]

    def leak(
        train: Images, target: Images, *args: object, **kwargs: object
    ) -> tuple[np.ndarray, dict[str, object]]:
        assert target.labels is not None
        return target.labels[va].astype(float), {}

    monkeypatch.setattr(experiment, "fit_predict", leak)
    with pytest.raises(ValueError, match="検証ラベル"):
        independent(rows, tr, va, config("E03"), device="cpu")


def test_csv(tmp_path: Path) -> None:
    p = tmp_path / "submission.csv"
    ids = np.array(["001", "000e00", "A"])
    frame = pd.DataFrame({"id": ids, TARGET: [0.0, 0.12456789012345678, 1.0]})
    frame.to_csv(p, index=False)
    np.testing.assert_array_equal(read_csv(p, ids), frame[TARGET])
    for bad in (frame.iloc[::-1], frame.iloc[:2], frame.assign(is_iceberg=np.inf)):
        bad.to_csv(p, index=False)
        with pytest.raises(ValueError):
            read_csv(p, ids)


def test_flip_only() -> None:
    from replicate import horizontal_flip

    x = torch.arange(40 * 3 * 2 * 4).reshape(40, 3, 2, 4)
    out = horizontal_flip(x, 0, 42)
    assert torch.equal(out, horizontal_flip(x, 0, 42))
    same = (out == x).flatten(1).all(1)
    flipped = (out == x.flip(-1)).flatten(1).all(1)
    assert (same | flipped).all() and flipped.any() and same.any()
