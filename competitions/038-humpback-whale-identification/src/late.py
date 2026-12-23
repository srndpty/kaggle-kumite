"""Late 提出の照合。Kaggle の提出一覧・手元の CSV・元の run や export を、役割ごとに突き合わせる。

- P0: 全行 `new_whale` の CSV。テストの未知割合を決めた提出なので、中身も確かめる
- baseline: E00 のテストの点数から作った CSV（`experiment.py --submission-from-cv E00`）。作成時の
  来歴（`analysis/submission-E00.json`）とも照合する
- final: P6 の選定記録の勝者を export した submission.csv そのもの。export の保存モデル・点数・閾値が、
  勝者の run と、そのモデルを学習した run のものと同じファイルであることも確かめる

    uv run python .../src/late.py --write p7-late-r2
    ... --audit p7-late-r2
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import experiment
import numpy as np
import p6
from analyze import write_or_audit
from data import NEW_WHALE, load_dataset, read_submission
from experiment import Evaluation, final_ranking, make_assess, make_evaluation, model_name

from kumite.late_submissions import (
    expect_equal,
    match_file_time,
    match_local_file,
    match_official,
)
from kumite.provenance import file_sha256
from kumite.quality_gates import Selection, audit_export, verify_selection
from kumite.runs import RunStore

P0, RECEIPT, OFFICIAL = "p0_submission.json", "late_submissions.json", "kaggle_submissions.json"
ROLES = ("baseline", "final")
BASELINE_RUN = "E00"
BASELINE_ORIGIN = "analysis/submission-E00.json"
EXPORT_DIR = "outputs/exports"
SCORES = ("submission_ref", "file_sha256", "public_score", "private_score")
Record = Mapping[str, Any]


def read_json(root: Path, name: str) -> dict[str, Any]:
    return json.loads((root / name).read_text(encoding="utf-8"))


def by_role(receipt: Record) -> dict[str, Record]:
    rows = {row["role"]: row for row in receipt["submissions"]}
    if tuple(rows) != ROLES or len(rows) != len(receipt["submissions"]):
        raise ValueError(f"提出の役割は {ROLES} を 1 件ずつ、この順で記録します: {list(rows)}")
    return rows


def check_csv(ref: object, path: Path, store: RunStore, run_id: str, ev: Evaluation) -> None:
    """提出した候補が、run のテストの点数から作り直した順位と、順序まで一致すること。"""
    data = ev.data
    ranked = final_ranking(store.load_array(run_id, "test_margin.npy"), data.n_ids)
    if not np.array_equal(read_submission(path, data.test_names, data.ids), ranked):
        raise ValueError(f"提出 {ref}: CSV が {run_id} の点数の順位と一致しません")


def check_dummy(path: Path, names: Sequence[str]) -> None:
    """全画像に `new_whale` だけを答えた CSV であること（スコアがテストの未知割合に等しくなる条件）。"""
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    if rows != [["Image", "Id"], *([name, NEW_WHALE] for name in names)]:
        raise ValueError(f"{path.name}: 全行 {NEW_WHALE} のダミー提出ではありません")


def check_baseline(root: Path, row: Record, store: RunStore, ev: Evaluation) -> None:
    """提出 CSV を作ったときの記録が、元の run と提出記録の両方に一致すること。"""
    origin = read_json(root, BASELINE_ORIGIN)
    expected = {
        "run_id": BASELINE_RUN,
        "plan": experiment.DEFAULT_PLAN,
        "data_hash": ev.data.data_hash,
        "split_hash": ev.split_hash,
        "test_margin_sha256": store.record(BASELINE_RUN).artifacts["test_margin.npy"],
        "submission": row["local_path"],
        "submission_sha256": row["file_sha256"],
    }
    for key in sorted({*origin, *expected}):
        expect_equal(row["submission_ref"], f"来歴の {key}", origin.get(key), expected.get(key))


def model_files(ev: Evaluation) -> list[str]:
    return [model_name(k) for k in range(len(ev.folds))]


def check_export(
    root: Path, export: str, selection: Selection, bundle: p6.P6Bundle, ev: Evaluation
) -> dict[str, str]:
    """export が検証済みの選定から作られ、中身が勝者とその親の成果物と同じファイルであること。"""
    recipe = bundle.recipes[selection.winner]
    record = audit_export(
        RunStore(root / EXPORT_DIR),
        export,
        artifact_contract=experiment.export_contract(ev, recipe, bundle.common),
        require_level="semantic_reverified",
        expected_selection=selection,
    ).record
    store = RunStore(root)
    trained = bundle.trained(recipe).name
    sources = {name: trained for name in model_files(ev)}
    sources |= {name: selection.winner for name in ("test_margin.npy", "thresholds.npy")}
    for name, run in sources.items():
        same = store.record(run).artifacts[name]
        expect_equal(export, f"{name}（{run} と同じファイル）", record.artifacts[name], same)
    return {name: record.artifacts[name] for name in sorted(record.artifacts)}


def export_file(root: Path, export_id: str, name: str) -> Path:
    return RunStore(root / EXPORT_DIR).artifact_path(export_id, name)


def check_late(root: Path, ev: Evaluation) -> dict[str, object]:
    p0, receipt, official = (read_json(root, name) for name in (P0, RECEIPT, OFFICIAL))
    expect_equal("一覧", "SHA-256", file_sha256(root / OFFICIAL), receipt["official_sha256"])
    rows, store = by_role(receipt), RunStore(root)
    match_official([p0, *rows.values()], official["submissions"])
    dummy = root / "outputs" / "submissions" / p0["file_name"]
    match_local_file(p0, dummy)
    check_dummy(dummy, ev.data.test_names)
    for row in rows.values():
        path = root / row["local_path"]
        match_local_file(row, path)
        match_file_time(row, path)
        check_csv(row["submission_ref"], path, store, row["run"], ev)

    baseline, final = rows["baseline"], rows["final"]
    expect_equal(baseline["submission_ref"], "Baseline の run", baseline["run"], BASELINE_RUN)
    check_baseline(root, baseline, store, ev)
    ref, export = final["submission_ref"], final["export"]
    bundle = p6.load_p6_plan(root)
    selection = verify_selection(
        store, bundle.to_selection_plan(), root / final["selection"], make_assess(ev)
    )
    expect_equal(ref, "最終モデル", final["run"], selection.winner)
    expect_equal(
        ref,
        "正式な成果物の場所",
        (root / final["local_path"]).resolve(),
        export_file(root, export, "submission.csv").resolve(),
    )
    files = check_export(root, export, selection, bundle, ev)
    expect_equal(ref, "export の CSV", final["file_sha256"], files["submission.csv"])
    return {
        "p0": {k: p0[k] for k in SCORES},
        **{role: {**{k: row[k] for k in SCORES}, "run": row["run"]} for role, row in rows.items()},
        "selection_scores": selection.scores,
        "export_files": files,
        "export_models_from": bundle.trained(bundle.recipes[selection.winner]).name,
        "limit": "提出一覧には提出ファイルのハッシュがない。中身の一致は、名前・バイト数・日時からの推定",
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="#038 Late 提出の照合")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write", metavar="ANALYSIS_ID")
    action.add_argument("--audit", metavar="ANALYSIS_ID")
    args = parser.parse_args(argv)
    root = experiment.COMPETITION_DIR
    bundle = p6.load_p6_plan(root)
    ev = make_evaluation(load_dataset(root), bundle)
    rows = by_role(read_json(root, RECEIPT))
    winner = str(rows["final"]["run"])
    evidence = export_file(root, rows["final"]["export"], "export_evidence.json")
    write_or_audit(
        args.write or args.audit,
        ev,
        RunStore(root),
        [BASELINE_RUN, *bundle.candidates],
        {"roles": list(ROLES)},
        lambda: check_late(root, ev),
        audit=bool(args.audit),
        extra_artifacts={
            BASELINE_RUN: ("test_margin.npy",),
            winner: ("test_margin.npy",),
            bundle.trained(bundle.recipes[winner]).name: model_files(ev),
        },
        extra_code=("late.py", "p6.py"),
        shared_code=("src/kumite/late_submissions.py", "src/kumite/quality_gates.py"),
        config_files=(
            *(P0, RECEIPT, OFFICIAL, BASELINE_ORIGIN, p6.P6_PLAN, bundle.audit_file),
            rows["final"]["selection"],
            *(row["local_path"] for row in rows.values()),
            evidence.relative_to(root).as_posix(),
        ),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
