"""実際の loss・推論・来歴検査に対する対照。"""

from pathlib import Path

import pytest
import torch
from core import aggregate, restore
from experiment import loss_part


@pytest.mark.parametrize("n", [23, 24, 32])
def test_tail(n: int) -> None:
    z = torch.randn(n, 11, requires_grad=True)
    y = torch.randint(2, z.shape).float()
    w = torch.arange(1, 12).float()
    expected = torch.nn.functional.binary_cross_entropy_with_logits(z, y, pos_weight=w)
    split = loss_part(z[:16], y[:16], w, n) + loss_part(z[16:], y[16:], w, n)
    torch.testing.assert_close(
        torch.autograd.grad(split, z)[0], torch.autograd.grad(expected, z)[0]
    )


def test_ensemble() -> None:
    z = [torch.full((2, 11), v) for v in (-8.0, 0.0, 2.0)]
    pred = aggregate(z)
    torch.testing.assert_close(pred, sum(t.sigmoid() for t in z) / 3)
    assert not torch.allclose(pred, torch.stack(z).mean(0).sigmoid())
    with pytest.raises(ValueError):
        aggregate(z[:2])
    z[1][0, 0] = torch.inf
    with pytest.raises(ValueError):
        aggregate(z)


def test_checkpoint_identity(tmp_path: Path) -> None:
    from torchvision.models import resnet18

    path = tmp_path / "fold0.pt"
    torch.save(
        dict(fold=0, run="E00", size=384, epoch=5, state=resnet18(num_classes=11).state_dict()),
        path,
    )
    restore(path, 0, "E00", 384)
    for args in [(1, "E00", 384), (0, "E02", 384), (0, "E00", 640)]:
        with pytest.raises(ValueError):
            restore(path, *args)


def test_pairs_and_bootstrap() -> None:
    import numpy as np
    from analysis import bootstrap, pairs

    y = np.array([[1], [0]] * 3).repeat(11, axis=1)
    p = np.array([[3], [2], [5], [4], [7], [6]]).repeat(11, axis=1) / 10
    f = np.repeat(np.arange(3), 2)
    stats = pairs(y, p, f)
    assert stats["within"]["macro"] == 1
    assert stats["between"]["macro"] == 0.5
    assert bootstrap(y, p, p, f, 20) == {"valid": 20, "invalid": 0, "interval": [0.0, 0.0]}
    bad = bootstrap(y, p, p, y[:, 0], 100)
    assert 0 < bad["valid"] < 100 and bad["valid"] + bad["invalid"] == 100


def test_embedded_source(tmp_path: Path) -> None:
    from typing import Any

    import pandas as pd
    from design import LABELS, UID
    from finalize import SPEC, notebook

    from kumite.kaggle_notebook import validate_notebook, write_notebook

    source = notebook("E01", 640, {"fold0.pt": "0" * 64})
    write_notebook(tmp_path, source, SPEC)
    scope: dict[str, Any] = {"__name__": "test"}
    exec(validate_notebook(tmp_path, source, SPEC), scope)
    pd.DataFrame([[1] * 12], columns=[UID, *LABELS]).to_csv(
        tmp_path / "sample_submission.csv", index=False
    )
    (tmp_path / "fold0.pt").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="fold0"):
        scope["predict"](tmp_path, tmp_path)
    (tmp_path / "fold0.pt").unlink()
    with pytest.raises(FileNotFoundError):
        scope["predict"](tmp_path, tmp_path)
