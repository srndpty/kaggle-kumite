"""#065 症例 (`StudyInstanceUID`) 単位の決定論的 5-fold 多ラベル層化分割と検証。"""

from __future__ import annotations

import numpy as np
import pandas as pd
from inputs import TARGET_COLUMNS

from kumite.crossfit import Split, split_roles
from kumite.provenance import array_sha256

SPLIT_VERSION = "mlskf_study_v1"
N_SPLITS = 5
SPLIT_SEED = 42


def _iterative_multilabel_stratified_folds(
    labels: np.ndarray,
    *,
    n_splits: int = N_SPLITS,
    seed: int = SPLIT_SEED,
) -> np.ndarray:
    """Sechidis et al. (2011) の決定論的 iterative stratification で多ラベル fold を割り当てる。"""
    n_samples, _ = labels.shape
    if n_samples < n_splits:
        raise ValueError(f"症例数 ({n_samples}) が n_splits ({n_splits}) より少ないです")

    rng = np.random.default_rng(seed)
    folds = np.full(n_samples, -1, dtype=np.int64)
    unassigned = np.ones(n_samples, dtype=bool)

    desired_per_fold = np.full(n_splits, n_samples / n_splits, dtype=np.float64)
    desired_label_per_fold = np.outer(
        np.full(n_splits, 1.0 / n_splits, dtype=np.float64),
        labels.sum(axis=0).astype(np.float64),
    )

    while unassigned.any():
        remaining_idx = np.flatnonzero(unassigned)
        remaining_counts = labels[remaining_idx].sum(axis=0)
        positive_labels = np.flatnonzero(remaining_counts > 0)

        if len(positive_labels) == 0:
            # 残余の全陰性症例は残余容量が最大の fold へ割り当てる
            order = rng.permutation(remaining_idx)
            for idx in order:
                max_cap = float(desired_per_fold.max())
                candidates = np.flatnonzero(np.isclose(desired_per_fold, max_cap, atol=1e-9))
                chosen = int(rng.choice(candidates)) if len(candidates) > 1 else int(candidates[0])
                folds[idx] = chosen
                unassigned[idx] = False
                desired_per_fold[chosen] -= 1.0
            break

        # 残余陽性数が最少のラベルを優先する（タイは番号昇順）
        min_count = int(remaining_counts[positive_labels].min())
        target_label = int(positive_labels[remaining_counts[positive_labels] == min_count][0])
        label_examples = remaining_idx[labels[remaining_idx, target_label] == 1]
        for idx in rng.permutation(label_examples):
            col_desire = desired_label_per_fold[:, target_label]
            max_desire = float(col_desire.max())
            candidates = np.flatnonzero(np.isclose(col_desire, max_desire, atol=1e-9))
            if len(candidates) > 1:
                sub_cap = desired_per_fold[candidates]
                max_cap = float(sub_cap.max())
                candidates = candidates[np.isclose(sub_cap, max_cap, atol=1e-9)]
            chosen = int(rng.choice(candidates)) if len(candidates) > 1 else int(candidates[0])
            folds[idx] = chosen
            unassigned[idx] = False
            desired_per_fold[chosen] -= 1.0
            desired_label_per_fold[chosen] -= labels[idx]

    return folds


def build_study_folds(
    train_df: pd.DataFrame,
    *,
    n_splits: int = N_SPLITS,
    seed: int = SPLIT_SEED,
) -> tuple[np.ndarray, list[Split], str]:
    """`train.csv` から症例単位 5-fold 分割を構築・検証し `(fold_ids, splits, split_hash)` を返す。"""
    if train_df["StudyInstanceUID"].duplicated().any():
        raise ValueError("StudyInstanceUID に重複があります")
    labels = train_df[list(TARGET_COLUMNS)].to_numpy(dtype=np.int64)
    fold_ids = _iterative_multilabel_stratified_folds(labels, n_splits=n_splits, seed=seed)

    splits: list[Split] = []
    all_idx = np.arange(len(train_df), dtype=np.int64)
    for fold in range(n_splits):
        val_idx = all_idx[fold_ids == fold]
        train_idx = all_idx[fold_ids != fold]
        splits.append((train_idx, val_idx))

    validate_study_folds(train_df, fold_ids, splits, n_splits=n_splits)
    split_hash = array_sha256(split_roles(len(train_df), splits))
    return fold_ids, splits, split_hash


def validate_study_folds(
    train_df: pd.DataFrame,
    fold_ids: np.ndarray,
    splits: list[Split],
    *,
    n_splits: int = N_SPLITS,
) -> None:
    """症例単位分割の排他性・網羅性・重複リーク禁止を厳密に検査する。"""
    n_rows = len(train_df)
    if len(fold_ids) != n_rows:
        raise ValueError(f"fold_ids の長さが不正です: {len(fold_ids)} != {n_rows}")
    if len(splits) != n_splits:
        raise ValueError(f"splits 数が不正です: {len(splits)} != {n_splits}")
    if set(int(x) for x in np.unique(fold_ids)) != set(range(n_splits)):
        raise ValueError(f"fold_ids の値域が 0..{n_splits - 1} と一致しません")

    studies = train_df["StudyInstanceUID"].astype(str).to_numpy()
    seen_val: set[int] = set()
    for fold, sp in enumerate(splits):
        tr, va = sp
        if tr.ndim != 1 or va.ndim != 1:
            raise ValueError(f"fold {fold} の train/val インデックスは 1 次元配列が必要です")
        if not np.issubdtype(tr.dtype, np.integer) or not np.issubdtype(va.dtype, np.integer):
            raise ValueError(f"fold {fold} の train/val インデックスは整数型が必要です")
        if len(tr) == 0 or len(va) == 0:
            raise ValueError(f"fold {fold} の train/val が空です")
        if (
            int(tr.min()) < 0
            or int(tr.max()) >= n_rows
            or int(va.min()) < 0
            or int(va.max()) >= n_rows
        ):
            raise ValueError(f"fold {fold} の train/val インデックスが範囲外 [0, {n_rows}) です")
        if len(np.unique(tr)) != len(tr) or len(np.unique(va)) != len(va):
            raise ValueError(f"fold {fold} の train/val インデックスに重複があります")
        if len(np.intersect1d(tr, va)) > 0:
            raise ValueError(f"fold {fold} で train と val の行が重複しています")
        overlap_studies = set(studies[tr]).intersection(set(studies[va]))
        if overlap_studies:
            raise ValueError(
                f"fold {fold} で同一 StudyInstanceUID が train/val に跨っています: "
                f"{len(overlap_studies)} 件"
            )
        expected_train = np.flatnonzero(fold_ids != fold)
        expected_val = np.flatnonzero(fold_ids == fold)
        if not np.array_equal(np.sort(tr), expected_train):
            raise ValueError(
                f"fold {fold} の train_idx が fold_ids != {fold} の補集合と一致しません"
            )
        if not np.array_equal(va, expected_val):
            raise ValueError(f"fold {fold} の val_idx が fold_ids == {fold} と一致しません")
        seen_val.update(int(i) for i in va)

    if len(seen_val) != n_rows:
        raise ValueError(f"OOF 被覆が不完全です: {len(seen_val)} != {n_rows}")
