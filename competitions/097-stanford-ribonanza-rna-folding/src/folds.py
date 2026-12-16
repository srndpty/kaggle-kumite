"""#097 の検証分割（20-mer 連結成分クラスタ単位 4-fold GroupKFold・Length-OOD 補助診断・リーク検査）。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kumite.crossfit import split_roles
from kumite.provenance import array_sha256

SPLIT_VERSION = "cluster20_gkf4_v1"
N_SPLITS = 4

# 補助診断（選定規則には使わない）の定義
LENGTH_OOD_SPECS: dict[str, tuple[int, int]] = {
    "ood_a": (177, 206),  # 学習 <=177 -> 検証 206（主 Length-OOD 診断）
    "ood_b": (170, 177),  # 学習 <=170 -> 検証 177（多クラスタ補助 Length-OOD 診断）
}


@dataclass(frozen=True)
class LengthOODSplit:
    """長さ方向の外挿能力を測る補助診断分割（検証クラスタ共有の学習行も除外済み）。"""

    name: str
    train_max_len: int
    val_len: int
    train_indices: np.ndarray  # int32
    val_indices: np.ndarray  # int32 (SN_filter==1 のみ)
    dropped_by_cluster: int
    n_val_clusters: int


def compute_sequence_clusters(sequences: list[str]) -> np.ndarray:
    """非プライマー先頭 20-mer (26:46) または中央 20-mer (60:80) を共有する配列を連結成分にまとめる。

    短鎖（合成テスト等、長さ < 80）でも安全に動作するよう、利用可能な範囲の部分文字列をキーにする。
    """
    n = len(sequences)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    seen1: dict[str, int] = {}
    seen2: dict[str, int] = {}
    for i, seq in enumerate(sequences):
        seq_len = len(seq)
        if seq_len >= 80:
            k1 = seq[26:46]
            k2 = seq[60:80]
        else:
            half = max(1, seq_len // 2)
            k1 = seq[:half]
            k2 = seq[half:]
        prev1 = seen1.get(k1)
        if prev1 is None:
            seen1[k1] = i
        else:
            union(i, prev1)
        prev2 = seen2.get(k2)
        if prev2 is None:
            seen2[k2] = i
        else:
            union(i, prev2)

    roots = np.array([find(i) for i in range(n)], dtype=np.int32)
    _, compact = np.unique(roots, return_inverse=True)
    return compact.astype(np.int32)


def make_cluster_splits(
    cluster_ids: np.ndarray,
    has_sn1: np.ndarray,
    n_splits: int = N_SPLITS,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """クラスタ単位で SN_filter==1 配列数と総配列数を均等配分する決定的な GroupKFold を生成する。"""
    cids = np.asarray(cluster_ids, dtype=np.int32)
    sn1 = np.asarray(has_sn1, dtype=np.bool_)
    if cids.ndim != 1 or sn1.ndim != 1 or len(cids) != len(sn1):
        raise ValueError("cluster_ids と has_sn1 は同じ長さの 1 次元配列が必要です")
    if n_splits < 2:
        raise ValueError(f"n_splits は 2 以上が必要です: {n_splits}")

    unique_clusters, inv = np.unique(cids, return_inverse=True)
    n_clusters = len(unique_clusters)
    if n_clusters < n_splits:
        raise ValueError(f"クラスタ数 ({n_clusters}) が n_splits ({n_splits}) 未満です")

    sn1_counts = np.bincount(inv, weights=sn1.astype(np.int64), minlength=n_clusters).astype(
        np.int64
    )
    tot_counts = np.bincount(inv, minlength=n_clusters).astype(np.int64)

    order = sorted(
        range(n_clusters),
        key=lambda idx: (-int(sn1_counts[idx]), -int(tot_counts[idx]), int(unique_clusters[idx])),
    )
    fold_sn1 = [0] * n_splits
    fold_tot = [0] * n_splits
    cluster_fold = np.empty(n_clusters, dtype=np.int32)
    for idx in order:
        target_fold = min(range(n_splits), key=lambda f: (fold_sn1[f], fold_tot[f], f))
        cluster_fold[idx] = target_fold
        fold_sn1[target_fold] += int(sn1_counts[idx])
        fold_tot[target_fold] += int(tot_counts[idx])

    row_folds = cluster_fold[inv]
    all_idx = np.arange(len(cids), dtype=np.int32)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for f in range(n_splits):
        val_mask = row_folds == f
        tr_idx = all_idx[~val_mask]
        va_idx = all_idx[val_mask]
        if tr_idx.size == 0 or va_idx.size == 0:
            raise ValueError(f"fold {f} の学習または検証が空です")
        splits.append((tr_idx, va_idx))

    check_sequence_group_disjoint(cids, splits)
    return splits


def make_length_ood_split(
    seq_len: np.ndarray,
    cluster_ids: np.ndarray,
    has_sn1: np.ndarray,
    *,
    train_max_len: int,
    val_len: int,
    name: str = "ood_custom",
) -> LengthOODSplit:
    """長さ方向 OOD 補助診断分割を生成する（検証クラスタを共有する学習行を厳密除外）。"""
    lens = np.asarray(seq_len, dtype=np.int32)
    cids = np.asarray(cluster_ids, dtype=np.int32)
    sn1 = np.asarray(has_sn1, dtype=np.bool_)
    if not (lens.shape == cids.shape == sn1.shape) or lens.ndim != 1:
        raise ValueError("seq_len, cluster_ids, has_sn1 は同じ長さの 1 次元配列が必要です")
    if train_max_len >= val_len:
        raise ValueError(f"train_max_len ({train_max_len}) < val_len ({val_len}) が必要です")

    val_mask = (lens == val_len) & sn1
    if not np.any(val_mask):
        raise ValueError(f"検証長 {val_len} の SN_filter==1 配列が存在しません")
    val_clusters = np.unique(cids[val_mask])

    raw_train_mask = lens <= train_max_len
    clean_train_mask = raw_train_mask & (~np.isin(cids, val_clusters))
    if not np.any(clean_train_mask & sn1):
        raise ValueError(
            f"検証クラスタ除外後の学習長 <= {train_max_len} に SN_filter==1 配列が存在しません"
        )

    tr_idx = np.flatnonzero(clean_train_mask).astype(np.int32)
    va_idx = np.flatnonzero(val_mask).astype(np.int32)
    if np.intersect1d(cids[tr_idx], cids[va_idx]).size > 0:
        raise ValueError("Length-OOD 分割で学習と検証のクラスタが重複しています")

    return LengthOODSplit(
        name=name,
        train_max_len=train_max_len,
        val_len=val_len,
        train_indices=tr_idx,
        val_indices=va_idx,
        dropped_by_cluster=int(raw_train_mask.sum() - clean_train_mask.sum()),
        n_val_clusters=int(val_clusters.size),
    )


def check_sequence_group_disjoint(
    cluster_ids: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, int]:
    """全行網羅・fold 間排他・クラスタ完全非重複を厳密検証する（sequence_group_disjoint）。"""
    cids = np.asarray(cluster_ids, dtype=np.int32)
    n = len(cids)
    seen_val = np.zeros(n, dtype=np.int32)
    for f, (tr_idx, va_idx) in enumerate(splits):
        tr = np.asarray(tr_idx, dtype=np.int64)
        va = np.asarray(va_idx, dtype=np.int64)
        if tr.size == 0 or va.size == 0:
            raise ValueError(f"fold {f} に空の分割があります")
        if int(tr.min()) < 0 or int(tr.max()) >= n or int(va.min()) < 0 or int(va.max()) >= n:
            raise ValueError(f"fold {f} に範囲外インデックスがあります")
        if np.intersect1d(tr, va).size > 0:
            raise ValueError(f"fold {f} で学習と検証の行が重複しています")
        if len(tr) + len(va) != n:
            raise ValueError(f"fold {f} が全行を網羅していません: {len(tr)} + {len(va)} != {n}")
        tr_clusters = np.unique(cids[tr])
        va_clusters = np.unique(cids[va])
        if np.intersect1d(tr_clusters, va_clusters).size > 0:
            raise ValueError(f"fold {f} で同一配列クラスタが学習と検証に跨っています")
        seen_val[va] += 1

    if not np.all(seen_val == 1):
        raise ValueError("全行がちょうど 1 回ずつ検証 fold に出現する必要があります")
    return {"n_rows": n, "n_folds": len(splits), "n_clusters": int(np.unique(cids).size)}


def restrict_splits_to_eval_rows(
    splits: list[tuple[np.ndarray, np.ndarray]],
    eval_seq_indices: np.ndarray,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """全配列インデックス上の分割から、OOF 評価対象配列（eval_seq_indices）上の分割へ写像する。"""
    eval_idx = np.asarray(eval_seq_indices, dtype=np.int64)
    n_eval = len(eval_idx)
    if n_eval == 0:
        raise ValueError("eval_seq_indices が空です")
    if np.any(np.diff(eval_idx) <= 0):
        raise ValueError("eval_seq_indices は厳密昇順である必要があります")

    eval_splits: list[tuple[np.ndarray, np.ndarray]] = []
    for _tr_idx, va_idx in splits:
        va_mask = np.isin(eval_idx, va_idx)
        tr_local = np.flatnonzero(~va_mask).astype(np.int32)
        va_local = np.flatnonzero(va_mask).astype(np.int32)
        if tr_local.size == 0 or va_local.size == 0:
            raise ValueError("評価対象配列において空の fold が生じました")
        eval_splits.append((tr_local, va_local))
    return eval_splits


def split_inner_train_val(
    outer_train_indices: np.ndarray,
    cluster_ids: np.ndarray,
    has_sn1: np.ndarray,
    *,
    val_fraction: float = 0.05,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """外側学習行のみからクラスタ単位の内部 early-stopping 検証集合を切り出す。

    外側検証行には一切アクセスせず、ラベル独立性を維持する。
    """
    tr = np.asarray(outer_train_indices, dtype=np.int32)
    tr_clusters = np.asarray(cluster_ids[tr], dtype=np.int32)
    tr_sn1 = np.asarray(has_sn1[tr], dtype=np.bool_)

    sn1_clusters = np.unique(tr_clusters[tr_sn1])
    if sn1_clusters.size < 2:
        raise ValueError("内部検証を作るのに十分な SN=1 クラスタがありません")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(sn1_clusters)
    n_inner_val = max(1, round(len(perm) * val_fraction))
    if n_inner_val >= len(perm):
        n_inner_val = len(perm) - 1
    inner_val_clusters = perm[:n_inner_val]
    is_inner_val = np.isin(tr_clusters, inner_val_clusters)
    inner_tr = tr[~is_inner_val]
    inner_va = tr[is_inner_val]
    if inner_tr.size == 0 or inner_va.size == 0:
        raise ValueError("内部学習または内部検証が空になりました")
    return inner_tr, inner_va


def compute_split_hash(n_rows: int, splits: list[tuple[np.ndarray, np.ndarray]]) -> str:
    """active split の SHA-256 を返す。"""
    return array_sha256(split_roles(n_rows, splits))
