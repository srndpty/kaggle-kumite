"""Late Submission の記録と、手元の成果物（CV run・export・提出 CSV）の対応を確かめる。

    uv run python competitions/028-web-traffic-time-series-forecasting/src/verify_p7.py \
        --write p7-late-receipt    # 保存した集計の照合は --audit
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from data import load_test_key, load_train, read_submission
from experiment import COMPETITION_DIR

from kumite.contracts import (
    AnalysisInputContract,
    AnalysisManifest,
    audit_analysis_bundle,
    write_analysis_bundle,
)
from kumite.paths import REPO_ROOT
from kumite.provenance import file_sha256
from kumite.runs import RunStore

OUTPUTS = COMPETITION_DIR / "outputs"
RECEIPT = COMPETITION_DIR / "late_submissions.json"
EXPORT_RUN = "F00"
CODE_FILES = tuple(
    f"competitions/028-web-traffic-time-series-forecasting/src/{name}"
    for name in ("data.py", "verify_p7.py")
)


def compute(store: RunStore, exports: RunStore) -> dict[str, object]:
    """提出 CSV のハッシュが記録と一致し、中身が選定 run の test 予測と一致することを確かめる。"""
    receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
    observation = COMPETITION_DIR / receipt["observation"]["path"]
    if file_sha256(observation) != receipt["observation"]["sha256"]:
        raise ValueError("Kaggle の提出一覧のハッシュが記録と一致しません")
    observed = {row["ref"]: row for row in json.loads(observation.read_text(encoding="utf-8"))}
    key = load_test_key(load_train().pages)
    meta = json.loads(
        exports.artifact_path(EXPORT_RUN, "export_meta.json").read_text(encoding="utf-8")
    )
    selection = json.loads((OUTPUTS / "selection-p6.json").read_text(encoding="utf-8"))
    if meta["winner"] != selection["winner"]:
        raise ValueError("export と選定記録の勝者が一致しません")
    paths: dict[str, tuple[Path, str]] = {
        "P3": (OUTPUTS / "late" / "E00.csv", "E00"),
        "P7": (exports.artifact_path(EXPORT_RUN, "submission.csv"), str(selection["winner"])),
    }
    out: dict[str, object] = {}
    for sub in receipt["submissions"]:
        row = observed[sub["ref"]]
        if (row["publicScore"], row["privateScore"]) != (sub["public"], sub["private"]):
            raise ValueError(f"{sub['ref']}: スコアが Kaggle の提出一覧と一致しません")
        if sub["phase"] not in paths:
            continue
        path, run = paths[sub["phase"]]
        digest = file_sha256(path)
        if digest != sub["file_sha256"] or path.stat().st_size != sub["file_bytes"]:
            raise ValueError(f"{path.name}: 提出記録のハッシュかバイト数と一致しません")
        pred = store.load_array(run, "test_pred.npy").astype(np.float64)
        gap = float(np.abs(read_submission(path, key) - pred).max())
        if gap != 0.0:
            raise ValueError(f"{path.name}: 提出の値が {run} の test_pred.npy と違います")
        out[sub["phase"]] = {
            "ref": sub["ref"],
            "run": run,
            "file_sha256": digest,
            "test_pred_sha256": store.record(run).artifacts["test_pred.npy"],
            "max_abs_vs_test_pred": gap,
        }
    out["export"] = {
        "id": EXPORT_RUN,
        "artifacts": dict(exports.record(EXPORT_RUN).artifacts),
        "model_runs": meta["model_runs"],
        "raw_parity_max_abs": meta["raw_parity_max_abs"],
        "selection_receipt_sha256": file_sha256(OUTPUTS / "selection-p6.json"),
    }
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", metavar="ANALYSIS_ID")
    group.add_argument("--audit", metavar="ANALYSIS_ID")
    args = parser.parse_args(argv)
    store, exports = RunStore(COMPETITION_DIR), RunStore(OUTPUTS / "exports")
    winner = json.loads((OUTPUTS / "selection-p6.json").read_text(encoding="utf-8"))["winner"]
    analysis_id = args.write or args.audit
    contract: AnalysisInputContract = {
        "analysis_id": analysis_id,
        "competition_id": "028",
        "input_runs": {
            r: {"test_pred.npy": store.record(r).artifacts["test_pred.npy"]}
            for r in ("E00", winner)
        },
        "code_files": {rel: file_sha256(REPO_ROOT / rel) for rel in CODE_FILES},
        "parameters": {"late_submissions_sha256": file_sha256(RECEIPT)},
        "external_outputs": {},
    }
    path = COMPETITION_DIR / "analysis" / f"{analysis_id}.json"
    if args.write:
        if path.exists():
            raise FileExistsError(f"既存の分析マニフェストは上書きしません: {path}")
        write_analysis_bundle(path, AnalysisManifest(**contract, results=compute(store, exports)))
        print(path.read_text(encoding="utf-8"))
        return 0
    report = audit_analysis_bundle(
        path,
        cv_store=store,
        repo_root=REPO_ROOT,
        recompute=lambda _m: compute(store, exports),
        require_level="analysis_reproduced",
        expected_inputs=contract,
    )
    print(f"audited: {path} level={report.level}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
