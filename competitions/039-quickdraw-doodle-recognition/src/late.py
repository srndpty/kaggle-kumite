"""Late 提出 4 件の照合。Kaggle の提出一覧・手元の CSV・元の成果物を、役割ごとに突き合わせる。

- P0: 公式の sample_submission.csv そのもの
- baseline: E00 の test 確率（3 組の平均）の上位 3 候補
- final: 最終決定（`final.py`）で採用したモデルの export の submission.csv そのもの
- reference: 同じ export の確率にクラス件数の均等化を掛けた、選定の対象外の参考提出（`balance.py`）

final と reference は同じ export から作るので、役割ごとに中身を作り直して取り違えを拒否する。

    uv run python .../src/late.py --write p7-late-r2
    ... --audit p7-late-r2
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import balance
import experiment
import final
import numpy as np
from analyze import EXPORT_DIR, GATE_CODE, write_or_audit
from data import Dataset, load_dataset, read_submission
from experiment import load_plan, make_evaluation
from metric import check_probabilities, top_classes

from kumite.late_submissions import (
    expect_equal,
    match_file_time,
    match_local_file,
    match_official,
)
from kumite.provenance import file_sha256
from kumite.runs import RunStore

P0, RECEIPT, OFFICIAL = "p0_submission.json", "late_submissions.json", "kaggle_submissions.json"
ROLES = ("baseline", "final", "reference")
BASELINE_RUN = "E00"
SHARED_CODE = ("src/kumite/late_submissions.py", GATE_CODE)
Record = Mapping[str, Any]


def read_json(name: str) -> dict[str, Any]:
    return json.loads((experiment.COMPETITION_DIR / name).read_text(encoding="utf-8"))


def by_role(receipt: Record) -> dict[str, Record]:
    rows = {row["role"]: row for row in receipt["submissions"]}
    if tuple(rows) != ROLES or len(rows) != len(receipt["submissions"]):
        raise ValueError(f"提出の役割は {ROLES} を 1 件ずつ、この順で記録します: {list(rows)}")
    return rows


def check_baseline(row: Record, path: Path, data: Dataset) -> dict[str, object]:
    ref, store = row["submission_ref"], RunStore(experiment.COMPETITION_DIR)
    expect_equal(ref, "Baseline の run", row["run"], BASELINE_RUN)
    prob = store.load_array(BASELINE_RUN, "test_prob.npy")
    check_probabilities(prob, len(data.test), len(data.classes))
    top = read_submission(path, data.test_key_id, data.classes)
    if not np.array_equal(top, top_classes(prob)):
        raise ValueError(f"提出 {ref}: CSV が {BASELINE_RUN} の確率の上位 3 件と一致しません")
    return {"run": BASELINE_RUN, "test_prob_sha256": store.record(BASELINE_RUN).artifacts["test_prob.npy"]}  # fmt: skip


def check_final(row: Record, path: Path, data: Dataset) -> dict[str, object]:
    ref = row["submission_ref"]
    decision, found = final.compute(data, row["export"])
    exports = RunStore(experiment.COMPETITION_DIR / EXPORT_DIR)
    official = exports.artifact_path(row["export"], "submission.csv")
    expect_equal(ref, "正式な成果物の場所", path.resolve(), official.resolve())
    expect_equal(ref, "最終モデル", row["run"], decision.winner)
    artifacts = exports.record(row["export"]).artifacts
    expect_equal(ref, "export の CSV", artifacts["submission.csv"], row["file_sha256"])
    expect_equal(
        ref, "export の証跡", artifacts["export_evidence.json"], row["export_evidence_sha256"]
    )
    return {
        "run": decision.winner,
        "export": row["export"],
        "decision": {"id": row["decision"], "sha256": final.check_saved(row["decision"], found)},
    }


def check_reference(row: Record, path: Path, data: Dataset, official: Record) -> dict[str, object]:
    ref = row["submission_ref"]
    for key in ("run", "export"):
        expect_equal(ref, f"参考提出の元の {key}", row[key], official[key])
    found = balance.reference_record(row["export"], path, data)
    return {
        "run": row["run"],
        "export": row["export"],
        "selected": False,
        "record": {"id": row["record"], "sha256": final.check_saved(row["record"], found)},
    }


def check_late(data: Dataset) -> dict[str, object]:
    root = experiment.COMPETITION_DIR
    p0, receipt, official = (read_json(name) for name in (P0, RECEIPT, OFFICIAL))
    if receipt["official_sha256"] != file_sha256(root / OFFICIAL):
        raise ValueError("Kaggle の提出一覧のハッシュが記録と違います")
    rows = by_role(receipt)
    match_official([p0, *rows.values()], official["submissions"])
    match_local_file(p0, root / "data" / p0["file_name"])
    paths = {role: root / row["local_path"] for role, row in rows.items()}
    for role, row in rows.items():
        match_local_file(row, paths[role])
        match_file_time(row, paths[role])
    links = {
        "baseline": check_baseline(rows["baseline"], paths["baseline"], data),
        "reference": check_reference(rows["reference"], paths["reference"], data, rows["final"]),
        "final": check_final(rows["final"], paths["final"], data),
    }
    keys = ("submission_ref", "file_sha256", "public_score", "private_score")
    return {
        "p0": {k: p0[k] for k in keys},
        **{role: {**{k: rows[role][k] for k in keys}, **links[role]} for role in ROLES},
        "limit": "提出一覧には提出ファイルのハッシュがない。中身の一致は、名前・バイト数・日時からの推定",
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="#039 Late 提出の照合")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write", metavar="ANALYSIS_ID")
    action.add_argument("--audit", metavar="ANALYSIS_ID")
    args = parser.parse_args(argv)
    data, root = load_dataset(), experiment.COMPETITION_DIR
    rows = by_role(read_json(RECEIPT))
    write_or_audit(
        args.write or args.audit,
        make_evaluation(data, load_plan(root)),
        RunStore(root),
        final.input_runs(),
        {"roles": list(ROLES)},
        lambda: check_late(data),
        audit=bool(args.audit),
        extra_code=("audited_source.py", "balance.py", "final.py", "late.py"),
        shared_code=SHARED_CODE,
        config_files=(
            *final.CONFIG_FILES,
            *(P0, RECEIPT, OFFICIAL),
            *(row["local_path"] for row in rows.values()),
            *(f"analysis/{rows[r][k]}.json" for r, k in (("final", "decision"), ("reference", "record"))),
        ),
        exports=(rows["final"]["export"],),
    )  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
