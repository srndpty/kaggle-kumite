"""#095 の検証分割（ドナー単位 3-fold GroupKFold・Forward Temporal 診断）と Multiome 評価マスク。"""

from __future__ import annotations

import hashlib
import json

import numpy as np

from kumite.crossfit import split_roles
from kumite.provenance import array_sha256

SPLIT_VERSION = "donor_gkf3_masked3512_v1"
TEMPORAL_SPLIT_VERSION = "temporal_fwd_v1"
TRAIN_DONORS = (13176, 31800, 32606)
N_FOLDS = len(TRAIN_DONORS)

# evaluation_ids.csv の実測: 全 16,780 Multiome 評価細胞がちょうど 3,512 遺伝子（15% 一様ランダム）
MULTI_EVAL_GENES_PER_CELL = 3_512
MULTI_EVAL_MASK_SEED = 20220907


def make_donor_splits(
    donors: np.ndarray, *, expected_donors: tuple[int, ...] = TRAIN_DONORS
) -> list[tuple[np.ndarray, np.ndarray]]:
    """各ドナーを 1 fold の検証集合にする GroupKFold 分割を生成する。"""
    donors = np.asarray(donors, dtype=np.int64)
    if donors.ndim != 1 or len(donors) == 0:
        raise ValueError("donors は空でない 1 次元配列である必要があります")
    present = tuple(sorted(int(v) for v in np.unique(donors)))
    if present != tuple(sorted(expected_donors)):
        raise ValueError(f"ドナー集合が期待と異なります: got={present}, expected={expected_donors}")

    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for val_donor in expected_donors:
        val_idx = np.flatnonzero(donors == val_donor)
        train_idx = np.flatnonzero(donors != val_donor)
        splits.append((train_idx, val_idx))
    split_roles(len(donors), splits)
    check_donor_group_disjoint(donors, splits)
    return splits


def make_temporal_split(
    days: np.ndarray, *, train_days: tuple[int, ...], val_day: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """既知ドナーの未来日付外挿を診断する 1-fold Forward Temporal 分割を生成する。"""
    days = np.asarray(days, dtype=np.int64)
    if days.ndim != 1 or len(days) == 0:
        raise ValueError("days は空でない 1 次元配列である必要があります")
    if any(d >= val_day for d in train_days):
        raise ValueError(f"学習日付に検証日付以降が含まれます: train={train_days}, val={val_day}")
    tr_idx = np.flatnonzero(np.isin(days, train_days))
    va_idx = np.flatnonzero(days == val_day)
    if len(tr_idx) == 0 or len(va_idx) == 0:
        raise ValueError(f"temporal 分割が空です: n_train={len(tr_idx)}, n_val={len(va_idx)}")
    splits = [(tr_idx, va_idx)]
    split_roles(len(days), splits)
    return splits


def make_multi_eval_mask(
    n_cells: int,
    n_genes: int,
    *,
    k_eval: int = MULTI_EVAL_GENES_PER_CELL,
    seed: int = MULTI_EVAL_MASK_SEED,
) -> np.ndarray:
    """テストの Multiome 評価構造（1 細胞あたり k_eval 遺伝子の一様非復元抽出）を模した決定的マスク。

    返り値: shape=(n_cells, k_eval), dtype=int32（各行は昇順の遺伝子インデックス）。
    """
    if n_cells <= 0 or n_genes <= 1:
        raise ValueError(f"無効な形状です: n_cells={n_cells}, n_genes={n_genes}")
    if not (2 <= k_eval <= n_genes):
        raise ValueError(f"k_eval は 2..n_genes の範囲である必要があります: {k_eval}/{n_genes}")
    rng = np.random.default_rng(seed)
    mask = np.empty((n_cells, k_eval), dtype=np.int32)
    for i in range(n_cells):
        cols = rng.choice(n_genes, size=k_eval, replace=False)
        cols.sort()
        mask[i] = cols.astype(np.int32, copy=False)
    return mask


def check_donor_group_disjoint(
    donors: np.ndarray, splits: list[tuple[np.ndarray, np.ndarray]]
) -> None:
    """全 fold で学習・検証間のドナー重複がなく、全行がちょうど 1 回検証されることを検証する。"""
    donors = np.asarray(donors, dtype=np.int64)
    split_roles(len(donors), splits)
    seen = np.zeros(len(donors), dtype=np.int64)
    for fold, (tr_idx, va_idx) in enumerate(splits):
        tr_donors = set(int(v) for v in np.unique(donors[tr_idx]))
        va_donors = set(int(v) for v in np.unique(donors[va_idx]))
        overlap = tr_donors & va_donors
        if overlap:
            raise ValueError(f"fold {fold} で学習・検証に同一ドナーが重複しています: {overlap}")
        seen[va_idx] += 1
    if not np.all(seen == 1):
        raise ValueError("検証被覆が不完全です（全行がちょうど 1 回検証される必要があります）")


def combined_split_hash(
    cite_donors: np.ndarray,
    cite_splits: list[tuple[np.ndarray, np.ndarray]],
    multi_donors: np.ndarray,
    multi_splits: list[tuple[np.ndarray, np.ndarray]],
    multi_eval_mask: np.ndarray,
) -> str:
    """CITE-seq / Multiome の active split と Multiome 評価マスクを結合した決定的な SHA-256 を返す。"""
    check_donor_group_disjoint(cite_donors, cite_splits)
    check_donor_group_disjoint(multi_donors, multi_splits)
    if multi_eval_mask.ndim != 2 or multi_eval_mask.shape[0] != len(multi_donors):
        raise ValueError(
            f"multi_eval_mask の形状が不正です: {multi_eval_mask.shape} vs n_multi={len(multi_donors)}"
        )
    payload = {
        "split_version": SPLIT_VERSION,
        "cite": array_sha256(split_roles(len(cite_donors), cite_splits)),
        "multi": array_sha256(split_roles(len(multi_donors), multi_splits)),
        "multi_eval_mask": array_sha256(np.ascontiguousarray(multi_eval_mask, dtype=np.int32)),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
