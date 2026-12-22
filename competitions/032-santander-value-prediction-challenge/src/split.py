"""行の鎖（同じ顧客とみられる行）をまとめた 5-fold と、その学習行の中の内側分割。"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from kumite.crossfit import Split, folds_to_splits, split_roles

SPLIT_VERSION = "chain-stratified-group5-v1"
N_FOLDS = 5
N_BINS = 10
SEED = 42


def _group_folds(y: np.ndarray, groups: np.ndarray, seed: int) -> np.ndarray:
    """log1p(target) の十分位で層化し、グループを割らない fold 番号。"""
    log_y = np.log1p(y)
    edges = np.unique(np.quantile(log_y, np.linspace(0, 1, N_BINS + 1)[1:-1]))
    bins = np.searchsorted(edges, log_y, side="right")
    folds = np.full(len(y), -1, dtype=np.int64)
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    for k, (_, valid) in enumerate(splitter.split(np.zeros(len(y)), bins, groups)):
        folds[valid] = k
    return folds


def build_folds(y: np.ndarray, train_chain: np.ndarray, seed: int = SEED) -> np.ndarray:
    folds = _group_folds(y, train_chain, seed)
    check_group_disjoint(train_chain, folds)
    return folds


def build_splits(y: np.ndarray, train_chain: np.ndarray, seed: int = SEED) -> list[Split]:
    return folds_to_splits(build_folds(y, train_chain, seed))


def check_group_disjoint(groups: np.ndarray, folds: np.ndarray) -> dict[str, object]:
    """fold 0〜4 が全て空でなく、どの鎖も 1 つの fold にだけ現れることを確かめる。"""
    if groups.shape != folds.shape or folds.ndim != 1:
        raise ValueError(f"鎖と fold の形が違います: {groups.shape}, {folds.shape}")
    if not np.issubdtype(folds.dtype, np.integer):
        raise ValueError(f"fold 番号は整数が必要です: {folds.dtype}")
    if set(np.unique(folds).tolist()) != set(range(N_FOLDS)):
        raise ValueError(f"fold は 0〜{N_FOLDS - 1} の全てが必要です: {np.unique(folds)}")
    pairs = np.unique(np.stack([groups, folds]), axis=1)
    n_groups = len(np.unique(groups))
    if pairs.shape[1] != n_groups:
        raise ValueError(f"{pairs.shape[1] - n_groups} 個の鎖が複数の fold にまたがります")
    return {"n_groups": n_groups, "fold_sizes": np.bincount(folds).tolist()}


def check_outer(splits: Sequence[Split], train_chain: np.ndarray) -> dict[str, object]:
    """学習に使う分割そのものを調べる。各 fold が全行を学習と検証に分け、全行を 1 回ずつ検証する。"""
    roles = split_roles(len(train_chain), splits)  # 空・整数以外・範囲外・重複・重なりを拒否する
    if (roles == 0).any() or not ((roles == 2).sum(axis=0) == 1).all():
        raise ValueError("外側の分割が全行を網羅していません")
    return check_group_disjoint(train_chain, (roles == 2).argmax(axis=0))


def build_inner(
    y_train: np.ndarray, train_chain: np.ndarray, train_idx: np.ndarray, seed: int = SEED
) -> Split:
    """外側の学習行を、木の数を決めるための (学習行, 検証行) に分ける。

    y_train は train_idx の行の target だけを、その順に並べたもの。返すのは元の行番号。
    """
    if len(y_train) != len(train_idx):
        raise ValueError("外側の学習行の target だけを渡してください")
    folds = _group_folds(y_train, train_chain[train_idx], seed)
    return train_idx[folds != 0], train_idx[folds == 0]


def check_inner(inner: Split, outer: Split, train_chain: np.ndarray) -> dict[str, object]:
    """内側の 2 群が外側の学習行をちょうど分け、鎖を共有しないことを確かめる。"""
    fit, stop = inner
    split_roles(len(train_chain), [inner])  # 空・整数以外・範囲外・重複・重なりを拒否する
    if not np.array_equal(np.sort(np.concatenate([fit, stop])), np.sort(outer[0])):
        raise ValueError("内側の行が外側の学習行と一致しません")
    if np.isin(train_chain[fit], train_chain[stop]).any():
        raise ValueError("内側の学習行と検証行が同じ鎖を共有しています")
    return {"n_fit": len(fit), "n_stop": len(stop)}
