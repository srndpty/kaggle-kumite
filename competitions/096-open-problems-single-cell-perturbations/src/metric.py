"""#096 公式評価指標 MRRMSE（Mean Row-wise Root Mean Squared Error）。"""

from __future__ import annotations

import numpy as np


def row_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """各行（実験条件）ごとの 18,211 遺伝子にわたる RMSE 配列を返す。"""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.ndim != 2 or yp.ndim != 2:
        raise ValueError(f"2 次元配列が必要です: y_true={yt.shape}, y_pred={yp.shape}")
    if yt.shape != yp.shape:
        raise ValueError(f"形状が一致しません: y_true={yt.shape}, y_pred={yp.shape}")
    if yt.shape[0] == 0 or yt.shape[1] == 0:
        raise ValueError(f"空の配列は採点できません: {yt.shape}")
    if not bool(np.isfinite(yt).all()) or not bool(np.isfinite(yp).all()):
        raise ValueError("y_true または y_pred に NaN / Inf が含まれています")
    diff = yt - yp
    return np.sqrt(np.mean(diff * diff, axis=1))


def mrrmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """行単位 RMSE の平均（小さいほど良い）。"""
    return float(np.mean(row_rmse(y_true, y_pred)))
