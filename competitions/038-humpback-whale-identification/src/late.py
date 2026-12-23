"""Late 提出の照合。Kaggle の提出一覧・手元の CSV・元の run や export を、役割ごとに突き合わせる。

- P0: 全行 `new_whale` の CSV
- baseline: E00 のテストの点数から作った CSV（`experiment.py --submission-from-cv E00`）
- final: P6 の選定記録の勝者を export した submission.csv そのもの

    uv run python .../src/late.py --write p7-late
    ... --audit p7-late
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import experiment
import numpy as np
import p6
from analyze import write_or_audit
from data import load_dataset, read_submission
from experiment import Evaluation, final_ranking, make_assess, make_evaluation

from kumite.late_submissions import (
    expect_equal,
    match_file_time,
    match_local_file,
    match_official,
)
from kumite.provenance import file_sha256
from kumite.quality_gates import verify_export, verify_selection
from kumite.runs import RunStore

P0, RECEIPT, OFFICIAL = "p0_submission.json", "late_submissions.json", "kaggle_submissions.json"
ROLES = ("baseline", "final")
BASELINE_RUN = "E00"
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


def export_file(root: Path, export_id: str, name: str) -> Path:
    return RunStore(root / EXPORT_DIR).artifact_path(export_id, name)


def check_late(root: Path, ev: Evaluation) -> dict[str, object]:
    p0, receipt, official = (read_json(root, name) for name in (P0, RECEIPT, OFFICIAL))
    expect_equal("一覧", "SHA-256", file_sha256(root / OFFICIAL), receipt["official_sha256"])
    rows, store = by_role(receipt), RunStore(root)
    match_official([p0, *rows.values()], official["submissions"])
    match_local_file(p0, root / "outputs" / "submissions" / p0["file_name"])
    for row in rows.values():
        path = root / row["local_path"]
        match_local_file(row, path)
        match_file_time(row, path)
        check_csv(row["submission_ref"], path, store, row["run"], ev)

    baseline, final = rows["baseline"], rows["final"]
    expect_equal(baseline["submission_ref"], "Baseline の run", baseline["run"], BASELINE_RUN)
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
    recipe = bundle.recipes[selection.winner]
    verify_export(
        RunStore(root / EXPORT_DIR),
        export,
        artifact_contract=experiment.export_contract(ev, recipe, bundle.common),
        require_level="semantic_reverified",
    )
    return {
        "p0": {k: p0[k] for k in SCORES},
        **{role: {**{k: row[k] for k in SCORES}, "run": row["run"]} for role, row in rows.items()},
        "selection_scores": selection.scores,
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
    evidence = export_file(root, rows["final"]["export"], "export_evidence.json")
    write_or_audit(
        args.write or args.audit,
        ev,
        RunStore(root),
        [BASELINE_RUN, *bundle.candidates],
        {"roles": list(ROLES)},
        lambda: check_late(root, ev),
        audit=bool(args.audit),
        extra_code=("late.py", "p6.py"),
        shared_code=("src/kumite/late_submissions.py", "src/kumite/quality_gates.py"),
        config_files=(
            *(P0, RECEIPT, OFFICIAL, p6.P6_PLAN, bundle.audit_file),
            rows["final"]["selection"],
            *(row["local_path"] for row in rows.values()),
            evidence.relative_to(root).as_posix(),
        ),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
