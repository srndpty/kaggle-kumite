"""学習と独立した読み取り検査の正常・異常対照。"""

from pathlib import Path

import numpy as np
import pytest
from audit_inputs import identity, inner
from audit_results import verify
from audit_stopping import fit, run
from test_audit_stopping import SMALL
from test_audit_stopping import sample as sample

from kumite.runs import RunStore


def test_saved_results(sample, tmp_path: Path):
    store = RunStore(tmp_path / "runs")
    ref = np.full(len(sample.train), np.nan)
    folds = []
    groups = []
    windows = {}
    for s in sample.splits("time"):
        ref[s[1]], info = fit(sample, s, SMALL)
        folds.append(info)
        group = [identity(sample, w) for w in [*inner(sample, s), s]]
        groups.append([i["start"] for i in group])
        windows.update({i["start"]: i for i in group})
    plan = dict(
        data="a" * 64,
        split="b" * 64,
        folds=folds,
        windows=windows,
        groups=groups,
        scores=[float(np.sqrt(np.nanmean(((sample.y - ref) / sample.y) ** 2)))],
    )
    run(sample, store, "r1", plan, ref, SMALL)
    assert verify(store, sample, plan, ref, SMALL)["complete"]
    with pytest.raises(ValueError, match="実行条件"):
        verify(store, sample, dict(plan, split="c" * 64), ref, SMALL)
    path = store.runs_dir / "P4E-C-r1" / "comparison.json"
    path.write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="comparison"):
        verify(store, sample, plan, ref, SMALL)
