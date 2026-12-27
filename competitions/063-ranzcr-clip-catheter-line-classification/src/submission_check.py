"""Kaggle 実行後に公開サンプルと封印済み export の対応を照合する。"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from design import ROOT, UID, checked_predictions
from finalize import CSV, EXPORTS, FILES, RECEIPT, finalize

from kumite.provenance import file_sha256


def compare(remote: Path, version: int, export_id: str = "final") -> None:
    finalize("verify", export_id)
    base = EXPORTS.artifact_path(export_id, CSV).parent
    ids = pd.read_csv(ROOT / "data/sample_submission.csv", dtype=str)[UID].to_numpy()
    left = checked_predictions(pd.read_csv(base / CSV), ids)
    right = checked_predictions(pd.read_csv(remote), ids)
    delta = np.abs(left - right)
    print("差の平均・最大", delta.mean(), delta.max())
    evidence = {
        "export": export_id,
        "version": version,
        "rows": len(ids),
        "selection_sha256": file_sha256(RECEIPT),
        "local": {
            name: file_sha256(base / name)
            for name in (
                *FILES,
                CSV,
                "submit.ipynb",
                "kernel-metadata.json",
                "export_evidence.json",
            )
        },
        "remote_csv_sha256": file_sha256(remote),
        "mean_abs_diff": float(delta.mean()),
        "max_abs_diff": float(delta.max()),
    }
    path = ROOT / f"public-{export_id}-v{version}.json"
    if path.exists():
        if json.loads(path.read_text()) != evidence:
            raise ValueError("既存の外部実行記録と不一致")
    else:
        if delta.max() > 1e-6:
            raise ValueError("環境間の差が許容差を超過。新規記録を中止")
        with path.open("x", encoding="utf-8", newline="\n") as out:
            json.dump(evidence, out, indent=2, allow_nan=False)
            out.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("remote", type=Path)
    parser.add_argument("--version", type=int, required=True)
    parser.add_argument("--export-id", choices=("final", "cpu"), default="final")
    args = parser.parse_args()
    compare(args.remote, args.version, args.export_id)
