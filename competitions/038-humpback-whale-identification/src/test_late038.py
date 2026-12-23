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
    Evaluation,
    SimpleNamespace(
        data=SimpleNamespace(test_names=NAMES, ids=IDS, n_ids=len(IDS), data_hash="d"),
        split_hash="s",
        folds=(None,),
    ),
)
type Case = tuple[Path, dict[str, Any], list[Any], Store]
FINAL = "outputs/exports/outputs/runs/F00/submission.csv"
SUBMITTED = "2026-12-24T00:00:00.000Z"


def margin(run: str) -> np.ndarray:
    seed = {"E00": 0, "P02": 1}[run]
    return np.random.default_rng(seed).uniform(-1, 1, (len(NAMES), len(IDS))).astype(np.float32)


class Store:
    """CV の run と export の F00。F00 の中身は、P01 のモデルと P02 の点数・閾値。"""

    def __init__(self) -> None:
        self.artifacts = {
            run: {n: f"{run}:{n}" for n in ("model_0.npz", "test_margin.npy", "thresholds.npy")}
            for run in ("E00", "P01", "P02")
        }
        p01, p02 = self.artifacts["P01"], self.artifacts["P02"]
        self.artifacts["F00"] = {**p02, "model_0.npz": p01["model_0.npz"]}

    def load_array(self, run_id: str, _name: str) -> np.ndarray:
        return margin(run_id)

    def record(self, run_id: str) -> SimpleNamespace:
        return SimpleNamespace(artifacts=self.artifacts[run_id])


def dump(path: Path, value: object) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def write_dummy(root: Path, p0: dict[str, Any], change: dict[str, str]) -> None:
    path = root / p0["local_path"]
    lines = ["Image,Id", *(f"{n},{change.get(n, 'new_whale')}" for n in NAMES)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    p0 |= {"file_bytes": path.stat().st_size, "file_sha256": file_sha256(path)}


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
def case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Case:
    p0 = row(tmp_path, 1, "E00", "outputs/submissions/p0.csv", 0.2)
    write_dummy(tmp_path, p0, {})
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
    store = Store()
    (tmp_path / "analysis").mkdir()
    dump(tmp_path / late.BASELINE_ORIGIN, {
        "run_id": "E00", "plan": "selection.toml", "data_hash": "d", "split_hash": "s",
        "test_margin_sha256": "E00:test_margin.npy", "submission": base["local_path"],
        "submission_sha256": base["file_sha256"],
    })  # fmt: skip
    store.artifacts["F00"]["submission.csv"] = final["file_sha256"]
    # 選定と export の再検証は実物を test_p6.py で通す。ここでは結果だけを置き換える
    bundle = SimpleNamespace(
        to_selection_plan=lambda: None, recipes={"P02": None}, common=None,
        trained=lambda _recipe: SimpleNamespace(name="P01"),
    )  # fmt: skip
    chosen = SimpleNamespace(winner="P02", scores={"P02": 0.8})
    monkeypatch.setattr(late.p6, "load_p6_plan", lambda _root: bundle)
    monkeypatch.setattr(late, "verify_selection", lambda *_: chosen)
    monkeypatch.setattr(late, "make_assess", lambda _ev: None)
    monkeypatch.setattr(late.experiment, "export_contract", lambda *_: None)
    monkeypatch.setattr(
        late, "audit_export", lambda *_, **__: SimpleNamespace(record=store.record("F00"))
    )
    monkeypatch.setattr(late, "RunStore", lambda _root: store)
    monkeypatch.setattr(
        late, "export_file", lambda root, e, n: root / f"outputs/exports/outputs/runs/{e}/{n}"
    )
    return tmp_path, receipt, official, store


def test_a_consistent_record_passes(case: Case) -> None:
    result = cast(dict[str, Any], late.check_late(case[0], EV))
    assert result["final"]["run"] == "P02" and result["final"]["private_score"] == 0.8


def test_the_final_run_must_be_the_selected_winner(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = SimpleNamespace(winner="P01", scores={})
    monkeypatch.setattr(late, "verify_selection", lambda *_: other)
    with pytest.raises(ValueError, match="最終モデル"):
        late.check_late(case[0], EV)


def test_a_copy_outside_the_export_is_rejected(case: Case) -> None:
    root, receipt, official, _ = case
    copy = row(root, 3, "P02", "outputs/submissions/submission.csv", 0.8)
    receipt["submissions"][1] |= {"local_path": copy["local_path"]}
    seal(root, receipt, official)
    with pytest.raises(ValueError, match="正式な成果物の場所"):
        late.check_late(root, EV)


@pytest.mark.parametrize("name", ["model_0.npz", "test_margin.npy", "thresholds.npy"])
def test_export_files_must_come_from_the_winner_and_its_parent(case: Case, name: str) -> None:
    """CSV の順位は同じまま、export の中身だけが別の run のものでも止まる。"""
    root, _, _, store = case
    store.artifacts["F00"][name] = f"E00:{name}"
    with pytest.raises(ValueError, match=name):
        late.check_late(root, EV)


def test_submitted_csv_must_be_the_exported_file(case: Case) -> None:
    root, _, _, store = case
    store.artifacts["F00"]["submission.csv"] = "0"
    with pytest.raises(ValueError, match="export の CSV"):
        late.check_late(root, EV)


@pytest.mark.parametrize(
    "key", ["run_id", "plan", "data_hash", "split_hash", "test_margin_sha256", "submission_sha256"]
)
def test_baseline_origin_must_match_the_run(case: Case, key: str) -> None:
    root = case[0]
    origin = late.read_json(root, late.BASELINE_ORIGIN)
    dump(root / late.BASELINE_ORIGIN, {**origin, key: "other"})
    with pytest.raises(ValueError, match=key):
        late.check_late(root, EV)


def test_dummy_must_answer_new_whale_for_every_image(tmp_path: Path) -> None:
    path = tmp_path / "p0.csv"
    row_ = {"local_path": path.name}
    write_dummy(tmp_path, row_, {})
    late.check_dummy(path, NAMES)
    for names in (NAMES[::-1], NAMES[:2]):  # 画像の並びや枚数が違う
        with pytest.raises(ValueError, match="ダミー"):
            late.check_dummy(path, names)
    for answer in ("w_1", "new_whale w_1"):
        write_dummy(tmp_path, row_, {"b.jpg": answer})
        with pytest.raises(ValueError, match="ダミー"):
            late.check_dummy(path, NAMES)


def test_the_official_list_must_match(case: Case) -> None:
    root, receipt, official, _ = case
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
