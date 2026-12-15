"""#067 の study 単位の検証分割。"""

import numpy as np
from labels import Labels
from sklearn.model_selection import StratifiedKFold

N_FOLDS = 5
SPLIT_SEED = 42
SPLIT_VERSION = "study-stratified-any-severe-5fold-v1"


def strata(labels: Labels) -> np.ndarray:
    """study ごとの層: 0=severe なし・moderate なし、1=moderate あり、2=severe あり。"""
    return labels.grades.max(axis=1).clip(min=0)


def assign_folds(labels: Labels) -> np.ndarray:
    """study 順の fold 番号。1 study は 1 行なので study をまたぐ重複は構造上起こらない。"""
    folds = np.full(len(labels.study_ids), -1, dtype=np.int8)
    splitter = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SPLIT_SEED)
    for fold, (_, valid) in enumerate(splitter.split(np.zeros(len(folds)), strata(labels))):
        folds[valid] = fold
    return folds


def check_study_disjoint(study_ids: tuple[int, ...], folds: np.ndarray) -> dict[str, list[int]]:
    """各 study が検証にちょうど 1 回現れ、学習と検証で study が重ならないことを確かめる。"""
    if len(set(study_ids)) != len(study_ids) or folds.shape != (len(study_ids),):
        raise ValueError("study ID の重複、または fold 配列の長さ不一致です")
    if set(folds.tolist()) != set(range(N_FOLDS)):
        raise ValueError("空の fold、または範囲外の fold 番号があります")
    ids = np.asarray(study_ids)
    for fold in range(N_FOLDS):
        if set(ids[folds == fold]) & set(ids[folds != fold]):
            raise ValueError(f"fold {fold} で学習と検証の study が重なります")
    return {"valid_sizes": [int((folds == fold).sum()) for fold in range(N_FOLDS)]}
