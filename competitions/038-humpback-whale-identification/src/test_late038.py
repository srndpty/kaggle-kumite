"""提出の照合。正しい記録が通り、CSV・勝者・成果物の場所・一覧を変えると止まること。"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import late
import numpy as np
import pytest
from data import TOP_K, write_submission
from experiment import Evaluation, final_ranking

from kumite.provenance import file_sha256
from kumite.runs import RunStore

NAMES = ("a.jpg", "b.jpg", "c.jpg")
IDS = tuple(f"w_{i}" for i in range(8))
EV = cast(
    Evaluation, SimpleNamespace(data=SimpleNamespace(test_names=NAMES, ids=IDS, n_ids=len(IDS)))
)
FINAL = "outputs/exports/outputs/runs/F00/submission.csv"
SUBMITTED = "2026-12-24T00:00:00.000Z"


def margin(run: str) -> np.ndarray:
    seed = {"E00": 0, "P02": 1}[run]
    return np.random.default_rng(seed).uniform(-1, 1, (len(NAMES), len(IDS))).astype(np.float32)


class Store:
    def load_array(self, run_id: str, _name: str) -> np.ndarray:
        return margin(run_id)


def dump(path: Path, value: object) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def seal(root: Path, receipt: dict[str, Any], official: list[dict[str, Any]]) -> None:
    dump(root / late.OFFICIAL, {"submissions": official})
    receipt["official_sha256"] = file_sha256(root / late.OFFICIAL)
    dump(root / late.RECEIPT, receipt)


def row(root: Path, ref: int, run: str, local: str, score: float) -> dict[str, Any]:
    path = root / local
    path.parent.mkdir(parents=True, exist_ok=True)
    write_submission(path, NAMES, final_ranking(margin(run), len(IDS)), IDS)
    os.utime(path, (1_766_000_000, 1_766_000_000))
    return {
        "run": run, "submission_ref": ref, "submitted_at_utc": SUBMITTED, "description": run,
        "status": "COMPLETE", "public_score": score, "private_score": score,
        "file_name": path.name, "file_bytes": path.stat().st_size,
        "file_mtime_utc": "2025-12-17T19:33:20+00:00", "file_sha256": file_sha256(path),
        "local_path": local,
    }  # fmt: skip


@pytest.fixture
def case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, dict[str, Any], list[Any]]:
    p0 = row(tmp_path, 1, "E00", "outputs/submissions/p0.csv", 0.2)
    base = {"role": "baseline", **row(tmp_path, 2, "E00", "outputs/submissions/E00.csv", 0.6)}
    final = {"role": "final", **row(tmp_path, 3, "P02", FINAL, 0.8)}
    final |= {"export": "F00", "selection": "outputs/selection-p6.json"}
    official = [
        {
            "ref": r["submission_ref"], "totalBytes": r["file_bytes"], "date": SUBMITTED,
            "description": r["description"], "errorDescription": "", "fileName": r["file_name"],
            "publicScore": str(r["public_score"]), "privateScore": str(r["private_score"]),
            "status": "COMPLETE",
        }
        for r in (p0, base, final)
    ]  # fmt: skip
    dump(tmp_path / late.P0, p0)
    receipt: dict[str, Any] = {"submissions": [base, final]}
    seal(tmp_path, receipt, official)
    # 選定と export の再検証は共通ライブラリ側でテスト済み。ここでは結果だけを置き換える
    bundle = SimpleNamespace(to_selection_plan=lambda: None, recipes={"P02": None}, common=None)
    chosen = SimpleNamespace(winner="P02", scores={"P02": 0.8})
    monkeypatch.setattr(late.p6, "load_p6_plan", lambda _root: bundle)
    monkeypatch.setattr(late, "verify_selection", lambda *_: chosen)
    monkeypatch.setattr(late, "make_assess", lambda _ev: None)
    monkeypatch.setattr(late.experiment, "export_contract", lambda *_: None)
    monkeypatch.setattr(late, "verify_export", lambda *_, **__: None)
    monkeypatch.setattr(late, "RunStore", lambda _root: Store())
    monkeypatch.setattr(
        late, "export_file", lambda root, e, n: root / f"outputs/exports/outputs/runs/{e}/{n}"
    )
    return tmp_path, receipt, official


def test_a_consistent_record_passes(case: tuple[Path, dict[str, Any], list[Any]]) -> None:
    result = cast(dict[str, Any], late.check_late(case[0], EV))
    assert result["final"]["run"] == "P02" and result["final"]["private_score"] == 0.8


def test_the_final_run_must_be_the_selected_winner(
    case: tuple[Path, dict[str, Any], list[Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    other = SimpleNamespace(winner="P01", scores={})
    monkeypatch.setattr(late, "verify_selection", lambda *_: other)
    with pytest.raises(ValueError, match="最終モデル"):
        late.check_late(case[0], EV)


def test_a_copy_outside_the_export_is_rejected(
    case: tuple[Path, dict[str, Any], list[Any]],
) -> None:
    root, receipt, official = case
    copy = row(root, 3, "P02", "outputs/submissions/submission.csv", 0.8)
    receipt["submissions"][1] |= {"local_path": copy["local_path"]}
    seal(root, receipt, official)
    with pytest.raises(ValueError, match="正式な成果物の場所"):
        late.check_late(root, EV)


def test_the_official_list_must_match(case: tuple[Path, dict[str, Any], list[Any]]) -> None:
    root, receipt, official = case
    official[2]["privateScore"] = "0.9"
    dump(root / late.OFFICIAL, {"submissions": official})
    with pytest.raises(ValueError, match="SHA-256"):
        late.check_late(root, EV)
    seal(root, receipt, official)  # ハッシュを付け直しても、スコアの違いで止まる
    with pytest.raises(ValueError):
        late.check_late(root, EV)


def test_a_csv_with_another_order_is_rejected(tmp_path: Path) -> None:
    ranked = final_ranking(margin("P02"), len(IDS))
    path = tmp_path / "s.csv"
    write_submission(path, NAMES, ranked, IDS)
    store = cast(RunStore, Store())
    late.check_csv(3, path, store, "P02", EV)
    swapped = ranked[:, [1, 0, *range(2, TOP_K)]]
    other = tmp_path / "swapped.csv"
    write_submission(other, NAMES, swapped, IDS)
    with pytest.raises(ValueError, match="順位と一致しません"):
        late.check_csv(3, other, store, "P02", EV)


@pytest.mark.parametrize(
    "roles", [["baseline"], ["final", "baseline"], ["baseline", "final", "final"]]
)
def test_each_role_is_recorded_once_in_order(roles: list[str]) -> None:
    with pytest.raises(ValueError, match="役割"):
        late.by_role({"submissions": [{"role": r} for r in roles]})
