"""公式履歴の保存値または再照会値と、選定・提出物・実験ログを読み取り専用で照合する。"""

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from design import assess_oof
from experiment import load
from finalize import CSV, EXPORTS, RECEIPTS, finalize, read_csv
from inputs import ROOT

from kumite.late_submissions import match_local_file, match_official
from kumite.provenance import file_sha256


def check(
    records: dict[str, dict[str, Any]],
    official: list[dict[str, Any]],
    logs: list[dict[str, Any]],
    receipts: dict[str, Path],
    exports: dict[str, Path],
    ids: np.ndarray,
) -> None:
    if set(records) != {"baseline", "final"} or len(ids) != 8424:
        raise ValueError("提出区分・件数")
    match_official(list(records.values()), official)
    for key, item in records.items():
        receipt = receipts[key]
        winner = json.loads(receipt.read_text("utf8"))["winner"]
        if (winner == "B00") != (key == "baseline") or winner != item["run_id"]:
            raise ValueError("選定不一致")
        (log,) = [r for r in logs if r["run_id"] == winner]
        directory = exports[key]
        evidence = directory / "export_evidence.json"
        csv = directory / CSV
        match_local_file(item, csv)
        read_csv(csv, ids)
        if item["description"] != f"Kumite 061 {key} {winner} {file_sha256(csv)}":
            raise ValueError("説明・CSV不一致")
        if (
            not file_sha256(receipt)
            == item["selection_sha256"]
            == file_sha256(directory / "selection.json")
            or file_sha256(evidence) != item["export_evidence_sha256"]
        ):
            raise ValueError("選定・exportハッシュ不一致")
        proof = json.loads(evidence.read_text("utf8"))
        if (
            proof["record"]["run_id"] != key
            or proof["artifacts"][CSV] != item["file_sha256"]
            or proof["record"]["inputs"][f"cv:{winner}/cv_evidence.json"]
            != log["artifacts"]["cv_evidence.json"]
        ):
            raise ValueError("exportと実験の対応")
        for v in (item["public_score"], item["private_score"], log["late_score"]):
            if type(v) not in (float, int) or not math.isfinite(v) or v < 0:
                raise ValueError("スコア不正")
        if item["private_score"] != log["late_score"] or log["competition_id"] != ROOT.name[4:]:
            raise ValueError("実験ログ不一致")


def verify(snapshot: Path | None = None) -> None:
    data = load()
    assess = assess_oof(*data)
    exports = {}
    for key in RECEIPTS:
        finalize("audit", key, data, assess)
        exports[key] = EXPORTS.artifact_path(key, CSV).parent
    records = json.loads((ROOT / "submissions.json").read_text("utf8"))
    logs = [
        json.loads(line) for line in (ROOT / "experiments.jsonl").read_text("utf8").splitlines()
    ]
    for path in [ROOT / "official.json", *([snapshot] if snapshot else [])]:
        check(records, json.loads(path.read_text("utf8")), logs, RECEIPTS, exports, data[1].ids)
        print("提出照合済み", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path)
    verify(parser.parse_args().snapshot)
