"""Late Submission の提出記録（外部評価 receipt）。

Kaggle 側の値（submission ref・提出時刻・状態・スコア・ファイル名・バイト数）は API で観測した値で、
`outputs/late/kaggle_observation.json` に保存してある（再取得はしない）。取得には kaggle CLI と同じ
Python 環境の `KaggleApi.competition_submissions` を使った。

ローカル側は毎回再検証する:
- 提出ファイルのバイト数とファイル名が Kaggle の記録と一致し、ファイルの更新時刻が提出時刻より前であること
- CV の fold 平均予測の提出は、run の `test_pred.npy`（ハッシュ照合済み）から同じバイト列の CSV を
  作り直せること
- 最終提出は export（`verify_export`）の `submission.csv` と一致し、export が持つ選定記録が
  `outputs/selection-p6r2.json` と一致し、その勝者が export のレシピであること
- 初回の選定（`outputs/selection-p6.json`）の勝者が E01-p6 で、その候補の公開と選定記録の書き込みが
  分析用の提出より前であること。再実行の選定（p6r2）と、候補のレシピ・順序・fold スコア・選定スコア・
  成果物（oof・test_pred・fold_states）のハッシュ・勝者のレシピがすべて同じであること

Kaggle の API は提出ファイルのハッシュを返さない。`file_sha256` はローカルに残したファイルを照合時に
ハッシュしたもので、提出時に Kaggle 側で計算された値ではない。

    uv run python competitions/027-drw-crypto-market-prediction/src/late_receipts.py --write
    uv run python competitions/027-drw-crypto-market-prediction/src/late_receipts.py --verify
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
from data import (
    EXPECTED_SHA256,
    SAMPLE_SUBMISSION_PATH,
    parse_sample_ids,
    read_verified,
    write_submission,
)
from experiment import COMPETITION_DIR

from kumite.provenance import file_sha256
from kumite.quality_gates import verify_export
from kumite.runs import RunStore

RECEIPT_PATH = COMPETITION_DIR / "late_submissions.json"
OBSERVATION_PATH = COMPETITION_DIR / "outputs" / "late" / "kaggle_observation.json"
EXPORT_STORE_DIR = COMPETITION_DIR / "outputs" / "exports"
RECEIPT_VERSION = 1

Purpose = Literal["baseline", "diagnostic", "final"]


@dataclass(frozen=True)
class LateSpec:
    ref: int
    phase: str
    purpose: Purpose
    run_id: str  # CV run（fold 平均予測）または export
    csv: str  # 競技ディレクトリからの相対パス
    selection_receipt: str | None = None  # 最終提出だけ


SPECS: tuple[LateSpec, ...] = (
    LateSpec(60178458, "P3", "baseline", "E00", "outputs/late/E00-foldavg.csv"),
    LateSpec(60181626, "P6", "diagnostic", "E01-p6", "outputs/late/E01-p6-foldavg.csv"),
    LateSpec(60181636, "P6", "diagnostic", "P01-p6", "outputs/late/P01-p6-foldavg.csv"),
    LateSpec(
        60182872,
        "P7",
        "final",
        "F00",
        "outputs/exports/outputs/runs/F00/submission.csv",
        selection_receipt="outputs/selection-p6r2.json",
    ),
)


def parse_utc(value: str) -> datetime:
    """Kaggle の時刻（タイムゾーンなし、UTC）と ISO 8601 の時刻を UTC の aware datetime にする。"""
    t = datetime.fromisoformat(value)
    return t.replace(tzinfo=UTC) if t.tzinfo is None else t.astimezone(UTC)


def observed_submission(observation: Mapping[str, Any], ref: int) -> dict[str, Any]:
    matches = [s for s in observation["submissions"] if s["ref"] == ref]
    if len(matches) != 1:
        raise ValueError(f"submission {ref} が観測記録に 1 件だけありません（{len(matches)} 件）")
    sub = cast(dict[str, Any], matches[0])
    if sub["status"] != "COMPLETE":
        raise ValueError(f"submission {ref} の状態が {sub['status']} です")
    return sub


def check_file_against_submission(path: Path, sub: Mapping[str, Any]) -> dict[str, Any]:
    """ローカルの提出ファイルが Kaggle の記録（名前・バイト数）と合い、提出時刻より前に書かれたかを照合する。"""
    if path.name != sub["file_name"]:
        raise ValueError(f"{path.name} が Kaggle のファイル名 {sub['file_name']} と違います")
    size = path.stat().st_size
    if size != sub["total_bytes"]:
        raise ValueError(
            f"{path.name}: {size} バイトで、Kaggle の記録 {sub['total_bytes']} と違います"
        )
    mtime = datetime.fromtimestamp(path.stat().st_mtime, UTC)
    submitted = parse_utc(sub["date_utc"])
    if mtime > submitted:
        raise ValueError(f"{path.name} は提出（{submitted}）より後に更新されています（{mtime}）")
    return {
        "file_sha256": file_sha256(path),
        "file_bytes": size,
        "file_mtime_utc": mtime.isoformat(timespec="seconds"),
    }


def csv_bytes_from_prediction(ids: np.ndarray, pred: np.ndarray) -> bytes:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "submission.csv"
        write_submission(out, ids, pred)
        return out.read_bytes()


def _kaggle_part(sub: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "submission_ref": sub["ref"],
        "submitted_at_utc": parse_utc(sub["date_utc"]).isoformat(timespec="milliseconds"),
        "description": sub["description"],
        "status": sub["status"],
        "public_score": float(sub["public_score"]),
        "private_score": float(sub["private_score"]),
        "file_name": sub["file_name"],
        "total_bytes": sub["total_bytes"],
    }


def bind_cv_submission(
    spec: LateSpec, sub: Mapping[str, Any], store: RunStore, ids: np.ndarray
) -> dict[str, Any]:
    path = COMPETITION_DIR / spec.csv
    local = check_file_against_submission(path, sub)
    record = store.record(spec.run_id)
    pred = store.load_array(spec.run_id, "test_pred.npy")
    if csv_bytes_from_prediction(ids, pred) != path.read_bytes():
        raise ValueError(
            f"{spec.csv} が {spec.run_id} の test_pred.npy から作り直した CSV と一致しません"
        )
    if parse_utc(record.created_at) > parse_utc(sub["date_utc"]):
        raise ValueError(f"{spec.run_id} の公開が提出より後です")
    return {
        **local,
        "source": {
            "kind": "cv_fold_average",
            "run_id": spec.run_id,
            "run_created_at": record.created_at,
            "test_pred_sha256": record.artifacts["test_pred.npy"],
            "regenerated_from_test_pred": True,
        },
    }


def bind_export_submission(
    spec: LateSpec, sub: Mapping[str, Any], export_store: RunStore, cv_store: RunStore
) -> dict[str, Any]:
    assert spec.selection_receipt is not None
    path = COMPETITION_DIR / spec.csv
    local = check_file_against_submission(path, sub)
    record = verify_export(export_store, spec.run_id)
    if local["file_sha256"] != record.artifacts["submission.csv"]:
        raise ValueError("提出ファイルが export の submission.csv と一致しません")
    receipt_path = COMPETITION_DIR / spec.selection_receipt
    receipt_sha = file_sha256(receipt_path)
    if receipt_sha != record.artifacts["selection.json"]:
        raise ValueError("export が持つ選定記録が選定 receipt と一致しません")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    winner = cast(str, receipt["winner"])
    winner_record = cv_store.record(winner)
    if winner_record.params["recipe"] != record.params["recipe"]:
        raise ValueError(f"export のレシピが選定の勝者 {winner} と違います")
    winner_input = f"cv:{winner}/test_pred.npy"
    if record.inputs.get(winner_input) != winner_record.artifacts["test_pred.npy"]:
        raise ValueError(f"export の入力に勝者 {winner} の成果物が記録されていません")
    export_created = parse_utc(record.created_at)
    if export_created > parse_utc(sub["date_utc"]):
        raise ValueError("export の公開が提出より後です")
    return {
        **local,
        "source": {
            "kind": "export",
            "export_id": spec.run_id,
            "export_created_at": record.created_at,
            "export_audit_level": "sealed_identity",
            "export_artifacts": dict(sorted(record.artifacts.items())),
            "selection_receipt": spec.selection_receipt,
            "selection_receipt_sha256": receipt_sha,
            "selection_plan": record.params["plan"],
            "selection_winner": winner,
            "winner_run_created_at": winner_record.created_at,
        },
    }


FIRST_SELECTION = "outputs/selection-p6.json"
RERUN_SELECTION = "outputs/selection-p6r2.json"
FIRST_ATTEMPT, RERUN_ATTEMPT = "p6", "p6r2"
EXPECTED_FIRST_WINNER = "E01-p6"
COMPARED_ARTIFACTS = ("oof.npy", "test_pred.npy", "fold_states.json")


def _recipe_of(run_id: str, attempt: str) -> str:
    suffix = f"-{attempt}"
    if not run_id.endswith(suffix):
        raise ValueError(f"{run_id} は attempt {attempt} の run ではありません")
    return run_id.removesuffix(suffix)


def check_selection_identity(
    first: Mapping[str, Any],
    rerun: Mapping[str, Any],
    runs: Mapping[str, Mapping[str, Any]],
    diagnostic_submitted: Sequence[datetime],
) -> dict[str, Any]:
    """初回の選定（p6）と再実行の選定（p6r2）が同じ結果であることと、初回の選定が分析用提出より前であることを照合する。

    runs: run_id → {"created_at", "fold_scores", "artifacts", "recipe"}（experiments.jsonl の記録）。
    """
    if first["winner"] != EXPECTED_FIRST_WINNER:
        raise ValueError(
            f"初回の選定の勝者が {first['winner']} です（{EXPECTED_FIRST_WINNER} のはず）"
        )
    first_cands = {_recipe_of(r, FIRST_ATTEMPT): r for r in first["plan"]["candidates"]}
    rerun_cands = {_recipe_of(r, RERUN_ATTEMPT): r for r in rerun["plan"]["candidates"]}
    if list(first_cands) != list(rerun_cands):
        raise ValueError("初回と再実行の候補（レシピと順序）が違います")
    if _recipe_of(rerun["winner"], RERUN_ATTEMPT) != _recipe_of(first["winner"], FIRST_ATTEMPT):
        raise ValueError("再実行の選定の勝者が初回と違うレシピです")
    for receipt in (first, rerun):
        for run_id, evidence_sha in receipt["evidence"].items():
            if runs[run_id]["artifacts"]["cv_evidence.json"] != evidence_sha:
                raise ValueError(
                    f"選定記録の {run_id} の証跡ハッシュが experiments.jsonl と違います"
                )
    candidates: list[dict[str, Any]] = []
    for recipe, a_id in first_cands.items():
        b_id = rerun_cands[recipe]
        a, b = runs[a_id], runs[b_id]
        if a["recipe"] != b["recipe"]:
            raise ValueError(f"{a_id} と {b_id} のレシピ設定が違います")
        if a["fold_scores"] != b["fold_scores"]:
            raise ValueError(f"{a_id} と {b_id} の fold スコアが違います")
        if first["scores"][a_id] != rerun["scores"][b_id]:
            raise ValueError(f"{a_id} と {b_id} の選定スコアが違います")
        for name in COMPARED_ARTIFACTS:
            if a["artifacts"][name] != b["artifacts"][name]:
                raise ValueError(f"{a_id} と {b_id} の {name} のハッシュが違います")
        candidates.append({"recipe": recipe, "first": a_id, "rerun": b_id})
    last_first_run = max(parse_utc(runs[r]["created_at"]) for r in first_cands.values())
    first_diagnostic = min(diagnostic_submitted)
    if last_first_run > first_diagnostic:
        raise ValueError("初回の選定の候補が、分析用の提出より後に公開されています")
    return {
        "first_winner": first["winner"],
        "rerun_winner": rerun["winner"],
        "identical_candidates": candidates,
        "compared": ["recipe", "fold_scores", "selection_score", *COMPARED_ARTIFACTS],
        "last_first_candidate_published_utc": last_first_run.isoformat(timespec="seconds"),
        "first_diagnostic_submitted_utc": first_diagnostic.isoformat(timespec="seconds"),
    }


def _run_summary(store: RunStore, run_id: str) -> dict[str, Any]:
    r = store.record(run_id)
    return {
        "created_at": r.created_at,
        "fold_scores": r.fold_scores,
        "artifacts": r.artifacts,
        "recipe": r.params["recipe"],
    }


def _selection_part(cv_store: RunStore, observation: Mapping[str, Any]) -> dict[str, Any]:
    first_path, rerun_path = COMPETITION_DIR / FIRST_SELECTION, COMPETITION_DIR / RERUN_SELECTION
    first = json.loads(first_path.read_text(encoding="utf-8"))
    rerun = json.loads(rerun_path.read_text(encoding="utf-8"))
    run_ids = [*first["plan"]["candidates"], *rerun["plan"]["candidates"]]
    runs = {r: _run_summary(cv_store, r) for r in run_ids}
    by_ref = {s["ref"]: s for s in observation["submissions"]}
    diagnostic = [parse_utc(by_ref[s.ref]["date_utc"]) for s in SPECS if s.purpose == "diagnostic"]
    checks = check_selection_identity(first, rerun, runs, diagnostic)
    first_mtime = datetime.fromtimestamp(first_path.stat().st_mtime, UTC)
    if first_mtime >= min(diagnostic):
        raise ValueError(f"{FIRST_SELECTION} の更新時刻が分析用の提出より後です")
    return {
        "first_receipt": FIRST_SELECTION,
        "first_receipt_sha256": file_sha256(first_path),
        "first_receipt_mtime_utc": first_mtime.isoformat(timespec="seconds"),
        "rerun_receipt": RERUN_SELECTION,
        "rerun_receipt_sha256": file_sha256(rerun_path),
        **checks,
        "note": (
            "selection-p6r2.json は export のソース照合のために同じ計画を attempt p6r2 で再実行した選定。"
            "候補の公開時刻は experiments.jsonl、選定記録の書き込み時刻はファイル更新時刻（補助で、"
            "暗号学的に保証された時刻ではない）"
        ),
    }


def _timeline(cv_store: RunStore, observation: Mapping[str, Any]) -> list[dict[str, str]]:
    """選定と外部評価の前後関係。run の公開時刻は experiments.jsonl、提出時刻は Kaggle の観測値。"""
    events: list[tuple[datetime, str, str]] = []
    for run_id in ("E00", "E01-p6", "P01-p6", "P04-p6", "E01-p6r2", "P04-p6r2"):
        t = parse_utc(cv_store.record(run_id).created_at)
        events.append((t, f"CV 公開 {run_id}", "experiments.jsonl"))
    for name in ("selection-p6.json", "selection-p6r2.json"):
        t = datetime.fromtimestamp((COMPETITION_DIR / "outputs" / name).stat().st_mtime, UTC)
        events.append((t, f"選定記録 {name} の書き込み", "ファイル更新時刻（補助）"))
    by_ref = {s["ref"]: s for s in observation["submissions"]}
    for spec in SPECS:
        t = parse_utc(by_ref[spec.ref]["date_utc"])
        events.append((t, f"提出 {spec.run_id}（{spec.purpose}）", "Kaggle API"))
    return [
        {"at_utc": t.isoformat(timespec="seconds"), "event": e, "source": s}
        for t, e, s in sorted(events)
    ]


def build_receipt() -> dict[str, Any]:
    observation = json.loads(OBSERVATION_PATH.read_text(encoding="utf-8"))
    cv_store = RunStore(COMPETITION_DIR)
    export_store = RunStore(EXPORT_STORE_DIR)
    ids = parse_sample_ids(
        read_verified(SAMPLE_SUBMISSION_PATH, EXPECTED_SHA256["sample_submission.csv"])
    )
    entries: list[dict[str, Any]] = []
    for spec in SPECS:
        sub = observed_submission(observation, spec.ref)
        if spec.purpose == "final":
            local = bind_export_submission(spec, sub, export_store, cv_store)
        else:
            local = bind_cv_submission(spec, sub, cv_store, ids)
        entries.append(
            {"phase": spec.phase, "purpose": spec.purpose, "kaggle": _kaggle_part(sub), **local}
        )
    return {
        "receipt_version": RECEIPT_VERSION,
        "competition": "drw-crypto-market-prediction",
        "observation": {
            "path": OBSERVATION_PATH.relative_to(COMPETITION_DIR).as_posix(),
            "sha256": hashlib.sha256(OBSERVATION_PATH.read_bytes()).hexdigest(),
            "source": observation["source"],
            "observed_at": observation["observed_at"],
        },
        "hash_provenance": (
            "Kaggle の API は提出ファイルのハッシュを返さない。file_sha256 はローカルに残した提出ファイルを"
            "照合時にハッシュした値で、Kaggle 側で計算した値ではない。提出物との対応は、ファイル名と"
            "バイト数の一致、更新時刻が提出時刻より前であること、元の成果物から同じバイト列を作り直せること"
            "（CV）または export の封印ハッシュとの一致（最終）で確かめた"
        ),
        "selection": _selection_part(cv_store, observation),
        "submissions": entries,
        "timeline": _timeline(cv_store, observation),
    }


def _dumps(obj: object) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="#027 Late Submission の提出記録")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--write", action="store_true", help="late_submissions.json を書く（上書きしない）"
    )
    mode.add_argument("--verify", action="store_true", help="作り直して保存済みの記録と照合する")
    args = parser.parse_args(argv)

    text = _dumps(build_receipt())
    if args.write:
        if RECEIPT_PATH.exists():
            raise FileExistsError(f"既存の提出記録は上書きしません: {RECEIPT_PATH}")
        RECEIPT_PATH.write_text(text, encoding="utf-8", newline="\n")
        print(f"written: {RECEIPT_PATH}")
        return 0
    if RECEIPT_PATH.read_text(encoding="utf-8") != text:
        raise ValueError(f"{RECEIPT_PATH} が作り直した記録と一致しません")
    print(f"verified: {RECEIPT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
