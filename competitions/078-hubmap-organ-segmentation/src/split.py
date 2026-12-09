"""#078 HuBMAP + HPA のドナーグループ単位の隔離ホールドアウトおよび 5-fold CV 分割。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from kumite.crossfit import Split, split_roles
from kumite.provenance import array_sha256

SPLIT_VERSION = "donor-group-holdout20-cv5-v1"
N_FOLDS = 5
HOLDOUT_RATIO_TARGET = 0.20


@dataclass(frozen=True)
class DatasetSplit:
    """隔離ホールドアウトと 5-fold CV 分割の完全な表現。"""

    split_version: str
    cv_indices: np.ndarray  # 元 train.csv における CV 開発セットの行インデックス (昇順)
    holdout_indices: np.ndarray  # 元 train.csv における隔離ホールドアウトの行インデックス (昇順)
    cv_splits: tuple[Split, ...]  # cv_indices 上の 0..len(cv_indices)-1 に対する 5-fold Split
    cv_split_hash: str
    holdout_hash: str
    donor_groups: tuple[str, ...]  # 全行のドナーグループ鍵


def make_donor_group_keys(df: pd.DataFrame) -> tuple[str, ...]:
    """`(organ, age, sex)` からドナーグループ鍵を生成する。"""
    keys: list[str] = []
    for organ, age, sex in zip(df["organ"], df["age"], df["sex"], strict=True):
        age_str = "NA" if pd.isna(age) else f"{round(float(age))}"
        sex_str = "NA" if pd.isna(sex) else str(sex)
        keys.append(f"{organ}|{age_str}|{sex_str}")
    return tuple(keys)


def build_donor_group_splits(
    df: pd.DataFrame,
    *,
    n_folds: int = N_FOLDS,
    seed: int = 42,
    split_version: str = SPLIT_VERSION,
) -> DatasetSplit:
    """全行から臓器層化ドナーグループ単位で隔離ホールドアウトと K-fold CV を構成する。

    各臓器で 1〜2 グループ（約 20% 相当、かつ CV 側に最低 n_folds グループを残す）を
    決定論的にホールドアウトへ割り当て、残りの CV 開発セットを StratifiedGroupKFold で分割する。
    """
    if len(df) == 0:
        raise ValueError("空の DataFrame からは分割を作成できません")

    groups = make_donor_group_keys(df)
    organs = df["organ"].astype(str).to_numpy()
    group_arr = np.asarray(groups, dtype=object)

    rng = np.random.default_rng(seed)
    holdout_group_set: set[str] = set()

    for organ in sorted(set(organs.tolist())):
        organ_mask = organs == organ
        organ_groups = sorted(set(group_arr[organ_mask].tolist()))
        if len(organ_groups) < n_folds + 1:
            raise ValueError(
                f"臓器 {organ!r} のグループ数 ({len(organ_groups)}) が n_folds+1 ({n_folds + 1}) 未満です"
            )
        # 臓器内グループをサイズとグループ名で整列後、決定論的にシャッフルして
        # 目標比率 (~20%) に最も近い 1〜2 グループを選択（CV 側に最低 n_folds グループを残す）
        group_sizes = {g: int(np.sum(group_arr == g)) for g in organ_groups}
        organ_total = int(np.sum(organ_mask))
        target_n = organ_total * HOLDOUT_RATIO_TARGET
        max_holdout_groups = max(1, len(organ_groups) - n_folds)

        perm = rng.permutation(len(organ_groups))
        ordered_groups = [organ_groups[int(i)] for i in perm]

        best_choice: tuple[str, ...] = (ordered_groups[0],)
        best_diff = abs(group_sizes[ordered_groups[0]] - target_n)

        # 1 グループ候補
        for g in ordered_groups:
            diff = abs(group_sizes[g] - target_n)
            if diff < best_diff:
                best_diff = diff
                best_choice = (g,)

        # 2 グループ候補（CV 側に n_folds グループ以上残る場合のみ）
        if max_holdout_groups >= 2:
            for i in range(len(ordered_groups)):
                for j in range(i + 1, len(ordered_groups)):
                    g1, g2 = ordered_groups[i], ordered_groups[j]
                    diff = abs((group_sizes[g1] + group_sizes[g2]) - target_n)
                    if diff < best_diff:
                        best_diff = diff
                        best_choice = (g1, g2)

        holdout_group_set.update(best_choice)

    is_holdout = np.asarray([g in holdout_group_set for g in groups], dtype=bool)
    holdout_indices = np.flatnonzero(is_holdout).astype(np.int64)
    cv_indices = np.flatnonzero(~is_holdout).astype(np.int64)

    cv_organs = organs[cv_indices]
    cv_groups = group_arr[cv_indices]

    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    cv_splits_list: list[Split] = []
    for tr_idx, va_idx in sgkf.split(np.zeros(len(cv_indices)), cv_organs, cv_groups):
        cv_splits_list.append(
            (
                np.asarray(tr_idx, dtype=np.int64),
                np.asarray(va_idx, dtype=np.int64),
            )
        )
    cv_splits = tuple(cv_splits_list)

    roles = split_roles(len(cv_indices), cv_splits)
    cv_split_hash = array_sha256(roles)
    holdout_hash = array_sha256(holdout_indices)

    ds_split = DatasetSplit(
        split_version=split_version,
        cv_indices=cv_indices,
        holdout_indices=holdout_indices,
        cv_splits=cv_splits,
        cv_split_hash=cv_split_hash,
        holdout_hash=holdout_hash,
        donor_groups=groups,
    )
    verify_donor_group_disjoint(df, ds_split)
    return ds_split


def verify_donor_group_disjoint(df: pd.DataFrame, ds_split: DatasetSplit) -> dict[str, object]:
    """隔離ホールドアウトと全 CV fold 間でドナーグループ重複が無く、全臓器が網羅されることを検証する。"""
    n_total = len(df)
    if len(ds_split.donor_groups) != n_total:
        raise ValueError("donor_groups の長さが DataFrame と一致しません")

    all_idx = np.concatenate([ds_split.cv_indices, ds_split.holdout_indices])
    if len(all_idx) != n_total or len(np.unique(all_idx)) != n_total:
        raise ValueError("cv_indices と holdout_indices が全行の直和分割になっていません")

    groups = np.asarray(ds_split.donor_groups, dtype=object)
    organs = df["organ"].astype(str).to_numpy()
    expected_organs = set(organs.tolist())

    cv_group_set = set(groups[ds_split.cv_indices].tolist())
    holdout_group_set = set(groups[ds_split.holdout_indices].tolist())
    overlap_ho = cv_group_set & holdout_group_set
    if overlap_ho:
        raise ValueError(
            f"CV とホールドアウト間でドナーグループが重複しています: {sorted(overlap_ho)}"
        )

    holdout_organs = set(organs[ds_split.holdout_indices].tolist())
    if holdout_organs != expected_organs:
        raise ValueError(
            f"ホールドアウトに欠落臓器があります: missing={sorted(expected_organs - holdout_organs)}"
        )

    cv_groups_arr = groups[ds_split.cv_indices]
    cv_organs_arr = organs[ds_split.cv_indices]
    seen_val: set[int] = set()
    fold_sizes: list[int] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(ds_split.cv_splits):
        tr_g = set(cv_groups_arr[tr_idx].tolist())
        va_g = set(cv_groups_arr[va_idx].tolist())
        overlap = tr_g & va_g
        if overlap:
            raise ValueError(
                f"fold {fold_idx} の学習・検証間でドナーグループが重複しています: {sorted(overlap)}"
            )
        va_organs = set(cv_organs_arr[va_idx].tolist())
        if va_organs != expected_organs:
            raise ValueError(
                f"fold {fold_idx} の検証セットに欠落臓器があります: {sorted(expected_organs - va_organs)}"
            )
        for idx in va_idx.tolist():
            if idx in seen_val:
                raise ValueError(f"検証行 {idx} が複数 fold に重複しています")
            seen_val.add(idx)
        fold_sizes.append(int(va_idx.size))

    if len(seen_val) != len(ds_split.cv_indices):
        raise ValueError("CV 検証行が cv_indices 全体を網羅していません")

    return {
        "n_total": n_total,
        "n_cv": int(ds_split.cv_indices.size),
        "n_holdout": int(ds_split.holdout_indices.size),
        "n_cv_groups": len(cv_group_set),
        "n_holdout_groups": len(holdout_group_set),
        "fold_val_sizes": fold_sizes,
    }
