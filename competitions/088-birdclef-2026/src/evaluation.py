"""公式 macro ROC-AUC のクラス別集計。"""

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import roc_auc_score


def validate_scores(target_shape: tuple[int, ...], scores: NDArray[np.floating]) -> None:
    if scores.shape != target_shape or not np.all(
        np.isfinite(scores) & (scores >= 0) & (scores <= 1)
    ):
        raise ValueError("Invalid prediction shape or probability")


def auc_columns(targets: NDArray[np.bool_], scores: NDArray[np.floating]) -> NDArray[np.float64]:
    validate_scores(targets.shape, scores)
    eligible = targets.any(axis=0) & (~targets).any(axis=0)
    result = np.full(targets.shape[1], np.nan, dtype=np.float64)
    for column in np.flatnonzero(eligible):
        result[column] = roc_auc_score(targets[:, column], scores[:, column])
    return result


def macro_auc(targets: NDArray[np.bool_], scores: NDArray[np.floating]) -> float:
    values = auc_columns(targets, scores)
    if not np.isfinite(values).any():
        raise ValueError("No class has both positive and negative examples")
    return float(np.nanmean(values))
