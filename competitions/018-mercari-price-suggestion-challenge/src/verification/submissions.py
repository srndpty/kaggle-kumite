"""Mercari の保存済み提出記録を検査する。ネットワーク接続・再生成は行わない。"""

import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from design import ROOT
from finalize import read_csv
from portable import SAMPLE, SIZE, stage_ids

from kumite.provenance import file_sha256

RECEIPTS = {"baseline": "baseline.json", "final": "selection.json"}
SLUG = "mercari-price-suggestion-challenge"


def require(ok: bool, name: str) -> None:
    if not ok:
        raise ValueError(f"提出記録が不正: {name}")


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def score(value: object, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (float, int))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"値が不正: {name}")
    return float(value)


def check_history(item: dict[str, Any], history: list[dict[str, str]]) -> None:
    hits = [r for r in history if r["ref"] == str(item["submission"])]
    require(len(hits) == 1, "公式提出ID")
    row = hits[0]
    require(
        row["status"] == "SubmissionStatus.COMPLETE" and row["fileName"] == "submission.csv",
        "公式状態",
    )
    require(
        datetime.fromisoformat(row["date"] + "+00:00") == datetime.fromisoformat(item["date_utc"]),
        "提出日時",
    )
    require(
        float(row["publicScore"]) == item["public"]
        and float(row["privateScore"]) == item["private"],
        "公式スコア",
    )


def check_export(
    root: Path, item: dict[str, Any], ids: np.ndarray, logs: dict[str, dict[str, Any]]
) -> None:
    key = item["export"]
    receipt = root / RECEIPTS[key]
    out = root / "outputs"
    export = out / "exports/outputs/runs" / key
    evidence = export / "export_evidence.json"
    ev = load(evidence)
    run = load(receipt)["winner"]
    require(run == item["run_id"] and run in logs, "選定winner")
    log = logs[run]
    require(
        log["competition_id"] == SLUG and score(log["late_score"], "late_score") == item["private"],
        "Private",
    )
    require(ev["record"]["run_id"] == key and ev["record"]["params"] == log["params"], "export構成")
    require(
        file_sha256(receipt) == item["selection_sha256"] == file_sha256(export / "selection.json"),
        "選定ハッシュ",
    )
    require(file_sha256(evidence) == item["export_evidence_sha256"], "export証跡")
    for name in ("selection.json", "submission.csv", "notebook.json"):
        require(file_sha256(export / name) == ev["artifacts"][name], name)
    script = out / f"script-{key}"
    meta = load(script / "kernel-metadata.json")
    require(
        meta["id"] == item["kernel"] == f"shion5/kumite-mercari-018-{key}"
        and meta["code_file"] == "run.py"
        and meta["competition_sources"] == [SLUG],
        "Notebook",
    )
    require(
        file_sha256(script / "run.py")
        == item["script_sha256"]
        == load(export / "notebook.json")["script_sha256"],
        "スクリプト",
    )
    local = export / "submission.csv"
    remote = out / f"remote-{key}/submission.csv"
    require(item["local_csv_sha256"] == ev["artifacts"]["submission.csv"], "ローカルCSV")
    require(file_sha256(remote) == item["remote_csv_sha256"], "Kaggle出力CSV")
    left, right = read_csv(local, ids), read_csv(remote, ids)
    require(item["id_order_equal"] is True, "ID順")
    require(np.allclose(right, left, rtol=1e-5, atol=1e-5), "価格許容差")
    require(
        float(np.max(np.abs(left - right))) == score(item["max_abs_price_error"], "価格差"),
        "最大価格差",
    )


def verify(root: Path, official: Path | None = None) -> None:
    manifest = load(root / "submissions.json")
    require(
        manifest["competition"] == SLUG and manifest["stage"] == 2 and manifest["rows"] == SIZE,
        "Stage 2",
    )
    items = manifest["submissions"]
    require(sorted(item["export"] for item in items) == sorted(RECEIPTS), "提出の過不足")
    files = load(root / "input-audit.json")["files"]
    require(manifest["sample_sha256"] == files[SAMPLE], "提出見本")
    ids = stage_ids(root / "data", files)
    logs: dict[str, dict[str, Any]] = {}
    for line in (root / "experiments.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        require(record["run_id"] not in logs, "run重複")
        logs[record["run_id"]] = record
    history = None
    if official is not None:
        with official.open(encoding="utf-8-sig", newline="") as f:
            history = list(csv.DictReader(f))
    seen: set[int] = set()
    for item in items:
        ref = item["submission"]
        require(type(ref) is int and ref > 0 and ref not in seen, "提出ID")
        seen.add(ref)
        require(item["status"] == "COMPLETE" and item["version"] == 1, "完了状態・版")
        score(item["public"], "Public")
        score(item["private"], "Private")
        check_export(root, item, ids, logs)
        if history is not None:
            check_history(item, history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--official", type=Path, help="Kaggle CLI の提出履歴CSV")
    args = parser.parse_args()
    verify(ROOT, args.official)
    print(
        "baseline・final の保存物を照合済み",
        "公式履歴CSVも一致" if args.official else "公式履歴は未照合",
    )
