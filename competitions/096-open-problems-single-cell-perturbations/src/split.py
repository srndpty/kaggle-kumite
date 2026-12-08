"""#096 の検証分割（主分割 celltype-anchor-v1 と診断分割 random-kfold-v1）と不変条件検査。"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from prepare import Dataset

from kumite.crossfit import Split

MAIN_SPLIT = "celltype-anchor-v1"
DIAGNOSTIC_SPLIT = "random-kfold-v1"


def anchor_compounds(dataset: Dataset) -> frozenset[str]:
    """テスト対象細胞型に共通して学習観測されているアンカー化合物集合を返す。"""
    test_cts = sorted(set(dataset.test_cell_type))
    if not test_cts:
        raise ValueError("テスト細胞型が空です")
    ct_sets: list[set[str]] = []
    for ct in test_cts:
        sms = {
            sm
            for row_ct, sm in zip(dataset.cell_type, dataset.sm_name, strict=True)
            if row_ct == ct
        }
        if not sms:
            raise ValueError(f"テスト細胞型 {ct!r} の学習行がありません")
        ct_sets.append(sms)
    common = set.intersection(*ct_sets)
    if not common:
        raise ValueError("テスト細胞型間に共通するアンカー化合物がありません")
    return frozenset(common)


def build_celltype_anchor_splits(dataset: Dataset) -> tuple[list[Split], tuple[str, ...]]:
    """テストの非対称欠測構造を再現する Leave-Cell-Type-Anchor 分割を構築する。

    テストに出現しない完全観測細胞型を 1 つずつ fold の検証対象細胞型とし、
    その細胞型の非アンカー化合物行（control=False）を検証、残りの全行を学習とする。
    """
    anchors = anchor_compounds(dataset)
    test_cts = set(dataset.test_cell_type)
    eval_cts = tuple(sorted(set(dataset.cell_type) - test_cts))
    if not eval_cts:
        raise ValueError("学習専用の評価対象細胞型がありません")

    all_idx = np.arange(dataset.n_train, dtype=np.int64)
    splits: list[Split] = []
    for ct in eval_cts:
        val_mask = np.array(
            [
                (row_ct == ct) and (sm not in anchors)
                for row_ct, sm in zip(dataset.cell_type, dataset.sm_name, strict=True)
            ],
            dtype=bool,
        )
        if not bool(val_mask.any()):
            raise ValueError(f"細胞型 {ct!r} の非アンカー検証行が 0 件です")
        if bool(dataset.control[val_mask].any()):
            raise ValueError(f"細胞型 {ct!r} の検証行に control=True が混入しています")
        train_idx = all_idx[~val_mask]
        val_idx = all_idx[val_mask]
        splits.append((train_idx, val_idx))
    return splits, eval_cts


def build_random_kfold_splits(
    dataset: Dataset,
    *,
    n_folds: int = 4,
    seed: int = 42,
) -> list[Split]:
    """主分割と同一の非アンカー評価行集合に対するランダム K-fold 診断分割。"""
    main_splits, _ = build_celltype_anchor_splits(dataset)
    eval_rows = np.sort(np.concatenate([val_idx for _, val_idx in main_splits]))
    if len(eval_rows) < n_folds:
        raise ValueError(f"評価対象行数 {len(eval_rows)} が fold 数 {n_folds} 未満です")
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(eval_rows)
    fold_chunks = np.array_split(shuffled, n_folds)
    all_idx = np.arange(dataset.n_train, dtype=np.int64)
    splits: list[Split] = []
    for chunk in fold_chunks:
        val_idx = np.sort(chunk.astype(np.int64, copy=False))
        val_mask = np.zeros(dataset.n_train, dtype=bool)
        val_mask[val_idx] = True
        train_idx = all_idx[~val_mask]
        splits.append((train_idx, val_idx))
    return splits


def build_splits(dataset: Dataset, split_name: str, *, seed: int = 42) -> list[Split]:
    """分割名から検証分割を生成する。"""
    if split_name == MAIN_SPLIT:
        splits, _ = build_celltype_anchor_splits(dataset)
        return splits
    if split_name == DIAGNOSTIC_SPLIT:
        return build_random_kfold_splits(dataset, n_folds=4, seed=seed)
    raise ValueError(f"未知の分割名です: {split_name!r}")


def verify_no_target_pair_overlap(
    dataset: Dataset,
    splits: Sequence[Split] | None = None,
) -> dict[str, object]:
    """検証対象（またはテスト）の (cell_type, sm_name) が学習側に混入しないことを検証する。"""
    train_pairs = list(zip(dataset.cell_type, dataset.sm_name, strict=True))
    test_pairs = list(zip(dataset.test_cell_type, dataset.test_sm_name, strict=True))

    test_overlap = set(train_pairs) & set(test_pairs)
    if test_overlap:
        raise ValueError(
            f"学習データとテストデータで (cell_type, sm_name) が重複しています: {len(test_overlap)} 件"
        )

    if splits is None:
        return {
            "scope": "export",
            "n_train": dataset.n_train,
            "n_test": dataset.n_test,
            "test_pair_overlap": 0,
        }

    fold_sizes: list[int] = []
    seen_val_rows: set[int] = set()
    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        tr_set = {train_pairs[int(i)] for i in tr_idx}
        va_set = {train_pairs[int(i)] for i in va_idx}
        pair_overlap = tr_set & va_set
        if pair_overlap:
            raise ValueError(
                f"fold {fold_idx} で検証対象の (cell_type, sm_name) が学習側に混入しています: {len(pair_overlap)} 件"
            )
        row_overlap = set(int(i) for i in tr_idx) & set(int(i) for i in va_idx)
        if row_overlap:
            raise ValueError(
                f"fold {fold_idx} で学習行と検証行が重複しています: {len(row_overlap)} 件"
            )
        if bool(dataset.control[va_idx].any()):
            raise ValueError(f"fold {fold_idx} の検証行に control=True が混入しています")
        val_row_set = {int(i) for i in va_idx}
        if seen_val_rows & val_row_set:
            raise ValueError(f"fold {fold_idx} で検証行が複数 fold に重複しています")
        seen_val_rows |= val_row_set
        fold_sizes.append(len(va_idx))

    return {
        "scope": "cv",
        "n_folds": len(splits),
        "total_val_rows": len(seen_val_rows),
        "fold_val_sizes": fold_sizes,
        "test_pair_overlap": 0,
    }
