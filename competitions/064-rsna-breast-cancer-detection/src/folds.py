"""#064 患者単位 StratifiedGroupKFold の生成と検証。"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from kumite.provenance import array_sha256

N_SPLITS = 5
SPLIT_SEED = 42
SPLIT_VERSION = "sgkf_patient_v1"


def make_patient_folds(
    train_df: pd.DataFrame,
    *,
    n_splits: int = N_SPLITS,
    seed: int = SPLIT_SEED,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray, str]:
    """`patient_id` をグループ、患者単位の `cancer` 有無を層とした StratifiedGroupKFold を返す。"""
    required = {"patient_id", "image_id", "laterality", "cancer"}
    missing = required - set(train_df.columns)
    if missing:
        raise ValueError(f"必須列が不足しています: {sorted(missing)}")

    # 同一 patient_id 内で層化ラベルが必ず一致するよう患者レベルの max(cancer) を使用
    patient_cancer = train_df.groupby("patient_id")["cancer"].max()
    y_strat = train_df["patient_id"].map(patient_cancer).to_numpy(dtype=np.int64)
    groups = train_df["patient_id"].to_numpy(dtype=np.int64)
    indices = np.arange(len(train_df), dtype=np.int64)

    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    fold_ids = np.full(len(train_df), -1, dtype=np.int32)
    for fold, (tr_idx, va_idx) in enumerate(splitter.split(indices, y_strat, groups)):
        tr = np.asarray(tr_idx, dtype=np.int64)
        va = np.asarray(va_idx, dtype=np.int64)
        splits.append((tr, va))
        fold_ids[va] = fold

    validate_patient_folds(train_df, splits, fold_ids)
    return splits, fold_ids, array_sha256(fold_ids)


def _check_index_array(arr: np.ndarray, n_rows: int, label: str) -> np.ndarray:
    """1 次元・整数型（bool 除外）・`[0, n_rows)` 範囲・非空を厳密検証する。"""
    idx = np.asarray(arr)
    if idx.ndim != 1 or len(idx) == 0:
        raise ValueError(f"{label} は非空の 1 次元配列が必要です: shape={idx.shape}")
    if idx.dtype == np.bool_ or not np.issubdtype(idx.dtype, np.integer):
        raise ValueError(f"{label} は整数型（bool 除外）が必要です: dtype={idx.dtype}")
    if (idx < 0).any() or (idx >= n_rows).any():
        raise ValueError(
            f"{label} に範囲外または負の index が含まれます: "
            f"min={int(idx.min())}, max={int(idx.max())}, n_rows={n_rows}"
        )
    return idx


def validate_patient_folds(
    train_df: pd.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray]],
    fold_ids: np.ndarray,
) -> None:
    """fold の index 完全性・網羅性・排他性・患者/`prediction_id` 非重複を検証する。"""
    n_rows = len(train_df)
    if not splits:
        raise ValueError("splits は 1 fold 以上必要です")
    if (
        fold_ids.shape != (n_rows,)
        or fold_ids.dtype == np.bool_
        or not np.issubdtype(fold_ids.dtype, np.integer)
    ):
        raise ValueError(f"fold_ids の形または型が不正です: {fold_ids.shape}, {fold_ids.dtype}")
    if (fold_ids < 0).any() or (fold_ids >= len(splits)).any():
        raise ValueError("fold_ids に未割り当てまたは範囲外の値があります")

    patients = train_df["patient_id"].to_numpy()
    pred_ids = (
        train_df["patient_id"].astype(str) + "_" + train_df["laterality"].astype(str)
    ).to_numpy()
    seen_val = np.zeros(n_rows, dtype=np.int32)

    for fold, (tr_raw, va_raw) in enumerate(splits):
        tr_idx = _check_index_array(tr_raw, n_rows, f"fold {fold} train")
        va_idx = _check_index_array(va_raw, n_rows, f"fold {fold} val")

        expected_train = np.flatnonzero(fold_ids != fold)
        expected_val = np.flatnonzero(fold_ids == fold)
        if not np.array_equal(np.sort(tr_idx), expected_train):
            raise ValueError(f"fold {fold} の train index 集合が不正です（重複・欠落・不一致）")
        if not np.array_equal(np.sort(va_idx), expected_val):
            raise ValueError(f"fold {fold} の val index 集合が不正です（重複・欠落・不一致）")

        tr_patients = set(patients[tr_idx].tolist())
        va_patients = set(patients[va_idx].tolist())
        overlap_p = tr_patients & va_patients
        if overlap_p:
            raise ValueError(f"fold {fold} で患者が学習・検証に跨っています: {len(overlap_p)} 件")

        tr_pids = set(pred_ids[tr_idx].tolist())
        va_pids = set(pred_ids[va_idx].tolist())
        overlap_pid = tr_pids & va_pids
        if overlap_pid:
            raise ValueError(f"fold {fold} で prediction_id が跨っています: {len(overlap_pid)} 件")

        seen_val[va_idx] += 1

    if not np.array_equal(seen_val, np.ones(n_rows, dtype=np.int32)):
        raise ValueError("OOF 検証行の被覆がちょうど 1 回ではありません")
