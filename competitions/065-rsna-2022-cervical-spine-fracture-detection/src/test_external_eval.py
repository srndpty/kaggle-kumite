"""外部評価 receipt の Kaggle 側照合（正常対照と異常対照）。"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from external_eval import bind_kaggle_evidence
from inputs import COMPETITION_SLUG

KERNEL = "user/kumite-rsna-cspine-065-submit-e01-export-x"
DATASET = "user/models-e00"


def _notebook(source: str, *, pretty: bool) -> str:
    nb = {
        "cells": [{"cell_type": "code", "source": source.splitlines(keepends=True)}],
        "nbformat": 4,
    }
    return json.dumps(nb, indent=2 if pretty else None)


def _case(tmp_path: Path) -> dict[str, Any]:
    meta = {
        "id": "user/kumite-rsna-cspine-065-submit-export-x",
        "id_no": 42,
        "enable_gpu": True,
        "enable_internet": False,
        "dataset_sources": ["user/wheel", DATASET],
        "kernel_sources": ["user/dicom-wheels"],
        "competition_sources": [COMPETITION_SLUG],
    }
    log = [
        {
            "stream_name": "stdout",
            "data": "device: cuda mode: submit ensemble: fold_sigmoid_mean_then_k083\n",
        },
        {
            "stream_name": "stdout",
            "data": "target_mode: public_commit n_dirs: 3\nwrote submission.csv 3 0.5\n",
        },
    ]
    obs = {
        "observed_at": "2026-12-20T11:47:41+00:00",
        "submission": {
            "ref": "123",
            "date": "2026-12-20 05:31:36",
            "description": "final (export_x)",
            "status": "SubmissionStatus.COMPLETE",
            "public_score": "0.5243",
            "private_score": "0.5817",
            "url": f"/code/{KERNEL}?scriptVersionId=999",
        },
        "kernel": {"ref": KERNEL, "last_run_time": "2026-12-20 05:28:24.357000"},
        "model_dataset": {
            "ref": DATASET,
            "current_version_number": 1,
            "last_updated": "2026-12-19 22:07:14.267000",
        },
    }
    return {
        "export_nb": _notebook("print('core')\nMODE = 'submit'\n", pretty=False),
        "pulled_nb": _notebook("print('core')\nMODE = 'submit'\n", pretty=True),
        "export_meta": meta,
        "pulled_meta": {**meta, "id": KERNEL},
        "log": log,
        "obs": obs,
    }


def _run(tmp_path: Path, case: dict[str, Any]) -> dict[str, object]:
    files = {
        "export_notebook": ("export.ipynb", case["export_nb"]),
        "pulled_notebook": ("pulled.ipynb", case["pulled_nb"]),
        "export_kernel_meta": ("export_meta.json", json.dumps(case["export_meta"])),
        "pulled_kernel_meta": ("pulled_meta.json", json.dumps(case["pulled_meta"])),
        "kernel_log": ("kernel.log", json.dumps(case["log"])),
        "observation": ("obs.json", json.dumps(case["obs"])),
    }
    paths: dict[str, Path] = {}
    for key, (name, text) in files.items():
        paths[key] = tmp_path / name
        paths[key].write_text(text, encoding="utf-8")
    return bind_kaggle_evidence(export_id="export_x", kernel_version=1, **paths)


def test_bind_kaggle_evidence_normal_control(tmp_path: Path) -> None:
    out = _run(tmp_path, _case(tmp_path))
    assert out["script_version_id"] == "999"
    assert out["kernel_log_target_mode"] == "public_commit"
    assert out["private_score"] == 0.5817 and out["model_dataset_version"] == 1


def _set(path: tuple[str, ...], value: object) -> Callable[[dict[str, Any]], None]:
    def mutate(case: dict[str, Any]) -> None:
        node = case
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value

    return mutate


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (_set(("pulled_nb",), _notebook("print('core')\nMODE = 'parity'\n", pretty=True)), "セル"),
        (_set(("obs", "submission", "url"), "/code/user/other?scriptVersionId=999"), "参照先"),
        (_set(("obs", "submission", "url"), f"/code/{KERNEL}"), "参照先"),
        (_set(("obs", "submission", "status"), "SubmissionStatus.PENDING"), "採点完了"),
        (_set(("obs", "submission", "description"), "other"), "export ID"),
        (_set(("obs", "model_dataset", "ref"), "user/models-e01"), "入力にありません"),
        (_set(("obs", "model_dataset", "last_updated"), "2026-12-20 06:00:00"), "実行後に更新"),
        (
            _set(("pulled_meta", "dataset_sources"), ["user/wheel", "user/models-e01"]),
            "dataset_sources",
        ),
        (_set(("pulled_meta", "enable_internet"), True), "実行設定"),
        (_set(("pulled_meta", "id"), "user/other"), "ID が観測値"),
        (
            _set(
                ("log",),
                [
                    {
                        "stream_name": "stdout",
                        "data": "ensemble: mean\ntarget_mode: x\nwrote submission.csv",
                    }
                ],
            ),
            "ログ",
        ),
    ],
)
def test_bind_kaggle_evidence_negative_controls(
    tmp_path: Path, mutate: Callable[[dict[str, Any]], None], match: str
) -> None:
    case = _case(tmp_path)
    mutate(case)
    with pytest.raises(ValueError, match=match):
        _run(tmp_path, case)
