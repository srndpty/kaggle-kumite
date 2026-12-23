"""D-open-id の分析が、保存した点数を正本から検証すること（合成データで実際に学習する）。"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import analyze
import audit
import experiment
import numpy as np
import open_id
import pytest
from data import Dataset
from experiment import load_plan, make_evaluation

Found = dict[str, dict[str, np.ndarray]]


def _swap(name: str, key: str) -> Callable[[dict[str, Any], Found], None]:
    def change(_doc: dict[str, Any], found: Found) -> None:
        value = found[name][key].copy()
        value[0] = ~value[0] if value.dtype == bool else value[0] + 1
        found[name][key] = value

    return change


def _doc(path: tuple[str, ...], value: object) -> Callable[[dict[str, Any], Found], None]:
    def change(doc: dict[str, Any], _found: Found) -> None:
        for key in path[:-1]:
            doc = doc[key]
        doc[path[-1]] = value

    return change


def test_open_id_scores_are_rebuilt_from_the_source(
    comp: Path, data: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(experiment, "COMPETITION_DIR", comp)
    audit.run_audit(data)
    open_id.train_and_score()
    ev = make_evaluation(data, load_plan(comp))
    work = comp / "outputs" / "d-open-id"

    def load() -> tuple[dict[str, Any], Found]:
        doc = json.loads((comp / analyze.OPEN_ID_RUNS).read_text(encoding="utf-8"))
        found: Found = {}
        for name in doc["runs"]:
            with np.load(work / f"{name}_scores.npz", allow_pickle=False) as archive:
                found[name] = {k: archive[k] for k in archive.files}
        return doc, found

    analyze.check_open_id(ev, *load(), work)
    # 片方のモデルだけを変えても止まる（以前は rows の一致しか見ていなかった）
    for message, change in (
        ("truth", _swap("E02", "truth")),
        ("is_held", _swap("E02", "is_held")),
        ("ap", _swap("E01", "ap")),
        ("threshold", _swap("E01", "threshold")),
        ("擬似未知の行", _doc(("held_rows_sha256",), "0")),
        ("学習入力", _doc(("runs", "E02", "inputs", "rows"), "0")),
        ("保存モデル", _doc(("runs", "E01", "model_sha256"), "0")),
        ("条件", _doc(("held_out_share",), 0.2)),
        ("データか分割", _doc(("split_hash",), "0")),
    ):
        doc, found = load()
        change(doc, found)
        with pytest.raises(ValueError, match=message):
            analyze.check_open_id(ev, doc, found, work)

    path = work / "E01_vectors.npy"
    np.save(path, np.load(path)[:, ::-1])  # 別の埋め込みに差し替える
    with pytest.raises(ValueError, match="保存モデルの出力"):
        analyze.check_open_id(ev, *load(), work)
