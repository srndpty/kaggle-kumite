"""RMSLE。学習と OOF は log1p 空間で扱い、そこでの RMSE が RMSLE と等しい。"""

import numpy as np


def rmsle(y: np.ndarray, pred: np.ndarray) -> float:
    """元の尺度の正解と予測から計算する。"""
    if y.shape != pred.shape or len(y) == 0:
        raise ValueError(f"形状が違うか空です: {y.shape}, {pred.shape}")
    if not (np.isfinite(y).all() and np.isfinite(pred).all()):
        raise ValueError("NaN/Inf があります")
    if (y < 0).any() or (pred < 0).any():
        raise ValueError("負の値があります")
    return float(np.sqrt(np.mean((np.log1p(pred) - np.log1p(y)) ** 2)))


def rmsle_log(y: np.ndarray, pred_log: np.ndarray) -> float:
    """元の尺度の正解と、log1p 空間の予測から計算する。

    `rmsle(y, expm1(pred_log))` と同じ入力契約にするため、非負化した後の予測だけを受け取る。
    """
    if y.shape != pred_log.shape or len(y) == 0:
        raise ValueError(f"形状が違うか空です: {y.shape}, {pred_log.shape}")
    if not (np.isfinite(y).all() and np.isfinite(pred_log).all()):
        raise ValueError("NaN/Inf があります")
    if (y < 0).any() or (pred_log < 0).any():
        raise ValueError("負の値があります")
    return float(np.sqrt(np.mean((pred_log - np.log1p(y)) ** 2)))
