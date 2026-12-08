"""#098 leash-BELKA の検証分割と不変条件検査。

EDA により以下が判明している:
1. test.parquet は「3 つの BB すべてが学習既出（share, 66.1%）」と
   「3 つの BB すべてが学習未知（non-share, 33.9%）」に完全に二分される。
2. train.parquet の BB2（693 種）と BB3（872 種）は 691 種が重複する共通プールである。

したがって、主分割 `bb-group-v1` では BB1 プールと BB2∪BB3 プールをそれぞれ 5 fold に分割し、
各 fold k について:
- 検証行: `val_fold == k`（share 2/3 + non-share 1/3、実陽性率保持）
  - non-share 検証分子は `bb1_fold == k AND bb2_fold == k AND bb3_fold == k`
  - share 検証分子は `bb1_fold != k AND bb2_fold != k AND bb3_fold != k`
- 学習行: `val_fold != k` かつ `bb1_fold != k AND bb2_fold != k AND bb3_fold != k`

これにより、fold k の non-share 検証分子の BB1/BB2/BB3 はすべて学習側に一切出現せず、
BB2/BB3 間の対称リークも完全に遮断される。
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from kumite.crossfit import Split

MAIN_SPLIT = "bb-group-v1"
DIAGNOSTIC_SPLIT = "random-mol-v1"
N_FOLDS = 5


def assign_bb_folds(
    bb_counts: np.ndarray,
    n_folds: int = N_FOLDS,
    seed: int = 42,
) -> np.ndarray:
    """BB の出現頻度（または陽性数）に応じて均等・決定論的に fold (0..n_folds-1) を割り当てる。"""
    counts = np.asarray(bb_counts, dtype=np.float64)
    if counts.ndim != 1 or counts.size < n_folds:
        raise ValueError(f"bb_counts の長さが不足しています: {counts.shape}")
    rng = np.random.default_rng(seed)
    # 同値タイを再現可能に崩してから降順ソートし、総和最小の fold へ貪欲割当
    jitter = rng.uniform(0.0, 1e-9, size=counts.size)
    order = np.argsort(-(counts + jitter), kind="mergesort")
    folds = np.full(counts.size, -1, dtype=np.int8)
    totals = np.zeros(n_folds, dtype=np.float64)
    sizes = np.zeros(n_folds, dtype=np.int64)
    for idx in order:
        # まず件数バランスを保ちつつ総和最小の fold を選ぶ
        min_size = int(sizes.min())
        candidates = np.flatnonzero(sizes <= min_size + 1)
        best_local = int(np.argmin(totals[candidates]))
        chosen = int(candidates[best_local])
        folds[idx] = chosen
        totals[chosen] += counts[idx]
        sizes[chosen] += 1
    if np.any(folds < 0):
        raise RuntimeError("BB fold 割当に失敗しました")
    return folds


def build_splits(
    bb_idx: np.ndarray,
    val_fold: np.ndarray,
    is_nonshare: np.ndarray,
    bb1_fold: np.ndarray,
    bb23_fold: np.ndarray,
    *,
    split_version: str = MAIN_SPLIT,
    n_folds: int = N_FOLDS,
    seed: int = 42,
) -> list[Split]:
    """指定された分割方式の Split リストを構築する。"""
    n_rows = bb_idx.shape[0]
    if bb_idx.shape != (n_rows, 3):
        raise ValueError(f"bb_idx は (N, 3) が必要です: {bb_idx.shape}")
    if val_fold.shape != (n_rows,) or is_nonshare.shape != (n_rows,):
        raise ValueError("val_fold / is_nonshare の形状が一致しません")

    if split_version == MAIN_SPLIT:
        f1 = bb1_fold[bb_idx[:, 0]]
        f2 = bb23_fold[bb_idx[:, 1]]
        f3 = bb23_fold[bb_idx[:, 2]]
        splits: list[Split] = []
        for k in range(n_folds):
            val_mask = val_fold == k
            train_mask = (val_fold != k) & (f1 != k) & (f2 != k) & (f3 != k)
            tr_idx = np.flatnonzero(train_mask)
            va_idx = np.flatnonzero(val_mask)
            if tr_idx.size == 0 or va_idx.size == 0:
                raise ValueError(f"fold {k} の学習または検証が空です")
            splits.append((tr_idx, va_idx))
        verify_nonshare_bb_disjoint(
            splits=splits,
            bb_idx=bb_idx,
            is_nonshare=is_nonshare,
        )
        return splits

    if split_version == DIAGNOSTIC_SPLIT:
        # 診断用: 検証対象集合（val_fold >= 0）を同一に保ったまま、ランダム分子分割で
        # BB 制約なしに学習行を使う（ランダム分割の楽観バイアスを K011 として定量確認するため）。
        rng = np.random.default_rng(seed)
        eval_rows = np.flatnonzero(val_fold >= 0)
        perm = rng.permutation(eval_rows)
        fold_chunks = np.array_split(perm, n_folds)
        all_rows = np.arange(n_rows, dtype=np.int64)
        splits = []
        for k in range(n_folds):
            va_idx = np.sort(fold_chunks[k])
            va_mask = np.zeros(n_rows, dtype=bool)
            va_mask[va_idx] = True
            tr_idx = all_rows[~va_mask]
            splits.append((tr_idx, va_idx))
        return splits

    raise ValueError(f"未対応の split_version です: {split_version!r}")


def verify_nonshare_bb_disjoint(
    *,
    splits: Sequence[Split],
    bb_idx: np.ndarray,
    is_nonshare: np.ndarray,
    mol_id: np.ndarray | None = None,
) -> dict[str, int]:
    """主分割のドメイン不変条件を検証する。

    検査内容:
    1. 各 fold で学習行と検証行に重複がないこと。
    2. 各 fold の non-share 検証行に含まれる BB1 は、同 fold 学習行の BB1 に 1 件も出現しないこと。
    3. 各 fold の non-share 検証行に含まれる BB2・BB3 の和集合は、同 fold 学習行の BB2・BB3 の和集合と
       完全に非交差であること（BB2/BB3 対称リークの遮断）。
    4. mol_id が与えられた場合、全 fold の検証行に重複分子が存在しないこと。
    """
    ns_all = np.asarray(is_nonshare, dtype=bool)
    total_val = 0
    total_nonshare = 0
    seen_val_mols: set[int] = set()

    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        tr_set = set(int(i) for i in tr_idx)
        va_set = set(int(i) for i in va_idx)
        if tr_set & va_set:
            raise ValueError(f"fold {fold_idx}: 学習行と検証行が重複しています")

        if mol_id is not None:
            va_mols = [int(m) for m in mol_id[va_idx]]
            if len(va_mols) != len(set(va_mols)):
                raise ValueError(f"fold {fold_idx}: 検証内に重複 mol_id が存在します")
            if seen_val_mols.intersection(va_mols):
                raise ValueError(f"fold {fold_idx}: 複数 fold にまたがる mol_id が存在します")
            seen_val_mols.update(va_mols)

        ns_va_idx = va_idx[ns_all[va_idx]]
        total_val += int(va_idx.size)
        total_nonshare += int(ns_va_idx.size)
        if ns_va_idx.size == 0:
            raise ValueError(f"fold {fold_idx}: non-share 検証分子が 0 件です")

        tr_bb1 = set(int(x) for x in np.unique(bb_idx[tr_idx, 0]))
        va_ns_bb1 = set(int(x) for x in np.unique(bb_idx[ns_va_idx, 0]))
        overlap_bb1 = tr_bb1 & va_ns_bb1
        if overlap_bb1:
            raise ValueError(
                f"fold {fold_idx}: non-share 検証 BB1 が学習 BB1 と {len(overlap_bb1)} 件重複しています"
            )

        tr_bb23 = set(int(x) for x in np.unique(bb_idx[tr_idx, 1:3]))
        va_ns_bb23 = set(int(x) for x in np.unique(bb_idx[ns_va_idx, 1:3]))
        overlap_bb23 = tr_bb23 & va_ns_bb23
        if overlap_bb23:
            raise ValueError(
                f"fold {fold_idx}: non-share 検証 BB2/BB3 が学習 BB2/BB3 と {len(overlap_bb23)} 件重複しています"
            )

    return {
        "n_folds": len(splits),
        "total_val_rows": total_val,
        "total_nonshare_rows": total_nonshare,
    }
