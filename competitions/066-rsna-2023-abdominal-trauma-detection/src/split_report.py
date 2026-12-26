"""#066 の P2。患者単位 5-fold を確定し、fold 別の件数とリーク検査の結果を記録する。

**初回作成と検証を分ける。** 既存の記録があるときは上書きせず、いま構築した分割と照合する。
記録には分割そのもの（`split_hash`）に加えて、入力データのハッシュ、分割コードのハッシュ、
患者 ID と fold の対応のハッシュを含める。P3 の学習入口はこの記録との一致を必須にする。

実行（リポジトリの根で）:
- 初回作成: `uv run python competitions/066-.../src/split_report.py --create`
- 照合: `uv run python competitions/066-.../src/split_report.py`
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from data import ANALYSIS_DIR, DATA_DIR, load_image_level_labels, load_labels, load_series_meta
from folds import (
    N_SPLITS,
    SPLIT_SEED,
    SPLIT_VERSION,
    build_patient_folds,
    validate_image_level_labels,
    validate_series_disjoint,
)
from sources import verify_sources
from targets import ALL_GROUPS, group_columns

from kumite.provenance import array_sha256, file_sha256, files_sha256

RECORD_PATH = ANALYSIS_DIR / "p2-split.json"
SRC_DIR = Path(__file__).resolve().parent
# 分割の結果を決めるコード。どれかが変われば照合で気付けるようにする。
SPLIT_CODE_FILES = (
    SRC_DIR / "folds.py",
    SRC_DIR / "targets.py",
    SRC_DIR.parents[2] / "src" / "kumite" / "multilabel_folds.py",
)
# 分割の入力になるデータ。系列メタは検査に使うだけだが、検査結果もこの記録に含まれる。
SPLIT_INPUT_FILES = ("train_2024.csv", "train_series_meta.csv")


def _code_hash() -> str:
    return files_sha256(SPLIT_CODE_FILES)


def _data_hash() -> str:
    return files_sha256(DATA_DIR / name for name in SPLIT_INPUT_FILES)


def validate_fold_array(fold_ids: np.ndarray, n_patients: int, *, n_splits: int = N_SPLITS) -> None:
    """fold 配列そのものを検査する。

    整数へ変換してからハッシュを取ると、0.9 のような値が 0 に落ちて正しい配列と同じ値になる
    （実測で衝突を確認した）。変換の前にここで弾く。
    """
    if fold_ids.ndim != 1:
        raise ValueError(f"fold_ids は 1 次元が必要です: ndim={fold_ids.ndim}")
    if not np.issubdtype(fold_ids.dtype, np.integer):
        raise ValueError(f"fold_ids は整数型が必要です: dtype={fold_ids.dtype}")
    if len(fold_ids) != n_patients:
        raise ValueError(f"fold_ids の長さが患者数と違います: {len(fold_ids)} != {n_patients}")
    if int(fold_ids.min()) < 0 or int(fold_ids.max()) >= n_splits:
        raise ValueError(
            f"fold_ids の値域が [0, {n_splits}) の外です: "
            f"[{int(fold_ids.min())}, {int(fold_ids.max())}]"
        )
    present = {int(value) for value in np.unique(fold_ids)}
    if present != set(range(n_splits)):
        raise ValueError(f"fold が欠けています: {sorted(present)}")


def _assignment_hash(patient_ids: np.ndarray, fold_ids: np.ndarray) -> str:
    """患者 ID と fold の対応を固定する。行順を変えても同じ値になるよう並べ替えてから取る。

    呼ぶ前に `validate_fold_array` を通すこと。ここでも型だけは確かめる。
    """
    if not np.issubdtype(fold_ids.dtype, np.integer):
        raise ValueError(f"fold_ids は整数型が必要です: dtype={fold_ids.dtype}")
    if not np.issubdtype(patient_ids.dtype, np.integer):
        raise ValueError(f"patient_id は整数型が必要です: dtype={patient_ids.dtype}")
    order = np.argsort(patient_ids, kind="stable")
    return array_sha256(
        np.stack([patient_ids[order].astype(np.int64), fold_ids[order].astype(np.int64)], axis=1)
    )


def build_report(
    labels: pd.DataFrame, series: pd.DataFrame, image_labels: pd.DataFrame
) -> tuple[np.ndarray, dict[str, Any]]:
    fold_ids, _splits, split_hash = build_patient_folds(labels)
    validate_fold_array(fold_ids, len(labels))
    validate_series_disjoint(labels, series, fold_ids)
    validate_image_level_labels(image_labels, series)

    per_fold: list[dict[str, Any]] = []
    series_per_patient = series.groupby("patient_id").size()
    for fold in range(N_SPLITS):
        mask = fold_ids == fold
        fold_labels = labels.loc[mask]
        counts = {
            column: int(fold_labels[column].sum())
            for group in ALL_GROUPS
            for column in group_columns(group)
            if not column.endswith("_healthy")
        }
        patients = fold_labels["patient_id"]
        per_fold.append(
            {
                "fold": fold,
                "n_patients": int(mask.sum()),
                "n_series": int(series_per_patient.reindex(patients).fillna(0).sum()),
                "any_injury": int(fold_labels["any_injury"].sum()),
                "injury_counts": counts,
            }
        )

    return fold_ids, {
        "split_version": SPLIT_VERSION,
        "split_hash": split_hash,
        "assignment_hash": _assignment_hash(labels["patient_id"].to_numpy(), fold_ids),
        "code_hash": _code_hash(),
        "data_hash": _data_hash(),
        "code_files": [path.name for path in SPLIT_CODE_FILES],
        "data_files": list(SPLIT_INPUT_FILES),
        "n_splits": N_SPLITS,
        "seed": SPLIT_SEED,
        "unit": "patient_id",
        "n_patients": len(labels),
        "n_series": len(series),
        "folds": per_fold,
        "leak_checks": {
            "patient_disjoint": True,
            "series_disjoint": True,
            "image_level_labels_match_series": True,
            "n_image_label_patients": int(image_labels["patient_id"].nunique()),
            "image_label_patients_per_fold": {
                str(fold): int(
                    labels.loc[fold_ids == fold, "patient_id"]
                    .isin(set(image_labels["patient_id"]))
                    .sum()
                )
                for fold in range(N_SPLITS)
            },
        },
    }


# 照合で一致していなければならない項目（記録は全項目を再構築できるので、全部を照合する）。
FIXED_KEYS = (
    "split_version",
    "split_hash",
    "assignment_hash",
    "code_hash",
    "data_hash",
    "code_files",
    "data_files",
    "n_splits",
    "seed",
    "unit",
    "n_patients",
    "n_series",
    "folds",
    "leak_checks",
)


def verify_split(record_path: Path = RECORD_PATH) -> dict[str, Any]:
    """記録された分割を、いま構築し直した分割と照合する。P3 の学習入口から呼ぶ。

    記録は `build_report` が全項目を再構築できるので、**記録全体の完全一致**を必須にする。
    一部のキーだけ見ていると、残りが書き換えられても気付けない。
    """
    if not record_path.is_file():
        raise FileNotFoundError(
            f"分割の記録がありません: {record_path}（先に --create で作成すること）"
        )
    verify_sources()
    record: dict[str, Any] = json.loads(record_path.read_text(encoding="utf-8"))
    _, rebuilt = build_report(load_labels(), load_series_meta(), load_image_level_labels())

    problems = [
        f"{key}: 記録 {record.get(key)!r} / 再構築 {rebuilt[key]!r}"
        for key in FIXED_KEYS
        if record.get(key) != rebuilt[key]
    ]
    unexpected = sorted(set(record) - set(rebuilt))
    if unexpected:
        problems.append(f"記録に覚えのない項目があります: {unexpected}")
    if problems:
        raise ValueError("分割が記録と一致しません:\n  " + "\n  ".join(problems))
    return record


def load_fold_ids(record_path: Path = RECORD_PATH) -> np.ndarray:
    """照合済みの分割を読み出す。学習はこの経路からしか fold を受け取らない。

    記録との一致だけでなく、保存配列そのものを検査し、さらに**その場で構築し直した配列と
    完全に一致する**ことまで確かめる。ハッシュ照合だけでは、整数変換で値が落ちる入力を見逃す。
    """
    record = verify_split(record_path)
    path = ANALYSIS_DIR.parent / "outputs" / "fold_ids.npy"
    if not path.is_file():
        raise FileNotFoundError(f"fold_ids.npy がありません: {path}")
    stored: np.ndarray = np.load(path)
    labels = load_labels()
    validate_fold_array(stored, len(labels), n_splits=int(record["n_splits"]))

    patient_ids = labels["patient_id"].to_numpy()
    if _assignment_hash(patient_ids, stored) != record["assignment_hash"]:
        raise ValueError("保存された fold_ids.npy が記録の assignment_hash と一致しません")
    rebuilt, _, _ = build_patient_folds(labels, n_splits=int(record["n_splits"]))
    if not np.array_equal(stored, rebuilt):
        raise ValueError("保存された fold_ids.npy が、構築し直した分割と一致しません")
    return stored


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--create", action="store_true", help="記録が無いときに新規作成する（既存は上書きしない）"
    )
    args = parser.parse_args()

    if RECORD_PATH.is_file():
        record = verify_split()
        print(f"分割は記録と一致しました: {RECORD_PATH}")
        for key in ("split_hash", "assignment_hash", "code_hash", "data_hash"):
            print(f"  {key:16} {record[key]}")
        return
    if not args.create:
        raise SystemExit(f"記録がありません: {RECORD_PATH}（作成するなら --create）")

    verify_sources()
    fold_ids, report = build_report(load_labels(), load_series_meta(), load_image_level_labels())
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    RECORD_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n"
    )
    output_dir = ANALYSIS_DIR.parent / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "fold_ids.npy", fold_ids)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"fold_ids.npy sha256 {file_sha256(output_dir / 'fold_ids.npy')}")


if __name__ == "__main__":
    main()
