"""保存済みの NLL キャッシュと Kaggle 出力を照合し、audit.json に記録する。学習・選定には使わない。

- E02-r3 が使ったキャッシュ（data/nll-cache-r3）、F01 の Kaggle Notebook が固定重みから計算した学習 NLL、
  現在のコードで固定重みから作り直した NLL（data/nll-cache-audit）を比べ、同じ CV で OOF AUC を出す
- F01・F02 の Kaggle 出力の提出 CSV を、確定済み export の提出 CSV と比べる
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from features import text_list_hash
from model import fit_probabilities, roc_auc
from train import COMP, load_cv

OUTPUTS = COMP / "outputs"
NLL_SOURCES = {
    "e02_r3_cache": COMP / "data" / "nll-cache-r3" / "train",
    "kaggle_f01": OUTPUTS / "f01-run" / "nll-cache" / "train",
    "regenerated": COMP / "data" / "nll-cache-audit" / "train",
}
SUBMISSIONS = {
    "F01": ("shion5/kumite-daigt-f01", 1, OUTPUTS / "f01-run"),
    "F02": ("shion5/kumite-daigt-f02", 1, OUTPUTS / "f02-run"),
}


def file_sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def spearman(left: np.ndarray, right: np.ndarray) -> float:
    """同順位の無い連続値どうしの順位相関。"""
    return float(np.corrcoef(left.argsort().argsort(), right.argsort().argsort())[0, 1])


def oof_auc(nll: np.ndarray, labels: np.ndarray, splits) -> float:
    oof = np.full(len(labels), np.nan)
    for train_idx, valid_idx in splits:
        oof[valid_idx] = fit_probabilities(
            nll[train_idx].reshape(-1, 1), labels[train_idx], nll[valid_idx].reshape(-1, 1)
        )
    return roc_auc(labels, oof)


def audit_nll(texts: list[str], labels: np.ndarray, splits) -> dict[str, object]:
    digest = text_list_hash(texts)
    values: dict[str, np.ndarray] = {}
    for name, folder in NLL_SOURCES.items():
        meta = json.loads((folder / "nll.json").read_text(encoding="utf-8"))
        if meta["text_hash"] != digest:
            raise ValueError(f"{name} の NLL は現在の学習表の本文と対応しません")
        values[name] = np.load(folder / "nll.npy", allow_pickle=False)
    base = values["e02_r3_cache"]
    return {
        "text_hash": digest,
        "sources": {
            name: {
                "nll_sha256": file_sha256(NLL_SOURCES[name] / "nll.npy"),
                "min": float(array.min()),
                "max": float(array.max()),
                "oof_auc": oof_auc(array, labels, splits),
                "max_abs_diff_from_e02_r3": float(np.abs(array - base).max()),
                "spearman_with_e02_r3": spearman(array, base),
            }
            for name, array in values.items()
        },
    }


def audit_submission(kernel: str, version: int, folder: Path, export_id: str) -> dict[str, object]:
    kaggle_path = folder / "submission.csv"
    export_path = OUTPUTS / "exports" / "outputs" / "runs" / export_id / "submission.csv"
    kaggle = pd.read_csv(kaggle_path)
    exported = pd.read_csv(export_path)
    if kaggle["id"].tolist() != exported["id"].tolist():
        raise ValueError(f"{export_id} の Kaggle 出力と export の id が一致しません")
    diff = np.abs(kaggle["generated"].to_numpy() - exported["generated"].to_numpy())
    return {
        "kernel": kernel,
        "version": version,
        "kaggle_submission_sha256": file_sha256(kaggle_path),
        "export_submission_sha256": file_sha256(export_path),
        "rows": len(kaggle),
        "max_abs_diff": float(diff.max()),
    }


def f01_nll_seconds() -> float:
    """F01 の Notebook ログで、学習側 NLL の最初の進捗から最後の進捗までの秒数。"""
    log = json.loads((OUTPUTS / "f01-run" / "kumite-daigt-f01.log").read_text(encoding="utf-8"))
    times = [event["time"] for event in log if event["data"].startswith("nll ")]
    done = [event["time"] for event in log if event["data"].startswith("nll 9151/9151")]
    return round(done[0] - times[0], 1)


def main() -> None:
    texts, labels, splits, evaluation = load_cv("prompt-v1")
    record = {
        "data_hash": evaluation.data_hash,
        "nll": audit_nll(texts, labels, splits),
        "kaggle_f01_train_nll_sec": f01_nll_seconds(),
        "submissions": {
            export_id: audit_submission(kernel, version, folder, export_id)
            for export_id, (kernel, version, folder) in SUBMISSIONS.items()
        },
    }
    path = COMP / "audit.json"
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
