"""課題単位の GroupKFold と、行単位の層化分割。"""

import numpy as np
from sklearn.model_selection import GroupKFold, StratifiedKFold

Split = tuple[np.ndarray, np.ndarray]
N_SPLITS = 2


def prompt_splits(prompt_ids: np.ndarray) -> list[Split]:
    """各検証 fold が1つの課題だけになるように分ける。課題は2つなので2分割。"""
    groups = np.asarray(prompt_ids)
    if groups.ndim != 1 or len(groups) < N_SPLITS:
        raise ValueError("課題番号は2件以上の1列が必要です")
    if len(np.unique(groups)) != N_SPLITS:
        raise ValueError("課題単位の分割には課題がちょうど2つ必要です")
    splits = [
        (train, valid)
        for train, valid in GroupKFold(n_splits=N_SPLITS).split(groups, groups=groups)
    ]
    for train, valid in splits:
        held = set(np.unique(groups[valid]).tolist())
        if len(held) != 1 or held <= set(np.unique(groups[train]).tolist()):
            raise ValueError("検証 fold が1つの未学習課題になっていません")
    return splits


def random_splits(labels: np.ndarray, seed: int) -> list[Split]:
    """同じ行数を、課題を無視して層化して分ける。"""
    y = np.asarray(labels)
    if y.ndim != 1 or len(np.unique(y)) < N_SPLITS:
        raise ValueError("層化分割には両方のクラスが必要です")
    return [
        (train, valid)
        for train, valid in StratifiedKFold(
            n_splits=N_SPLITS, shuffle=True, random_state=seed
        ).split(y, y)
    ]
