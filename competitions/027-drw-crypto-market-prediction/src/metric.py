"""公式指標: 予測と label の Pearson 相関係数（test 全行で 1 つ）。"""

from __future__ import annotations

import numpy as np


def _unit_centered(v: np.ndarray, name: str) -> np.ndarray:
    """最大絶対値で割ってから中心化し、長さ 1 にする。

    Pearson は正のスケール変換に不変なので、先に割っても値は変わらない。
    割らずに二乗和を取ると、有限でも極端に大きい値で overflow する。
    """
    scale = float(np.max(np.abs(v)))
    if scale == 0.0:
        raise ValueError(f"{name} がすべて 0 で、相関を定義できません")
    u = v / scale
    u = u - u.mean()
    norm = float(np.linalg.norm(u))
    if norm == 0.0 or not np.isfinite(norm):
        raise ValueError(f"{name} の分散が 0 で、相関を定義できません")
    return u / norm


def pearson(y: np.ndarray, pred: np.ndarray) -> float:
    """Pearson 相関係数。相関が定義できない入力や、範囲外の結果は ValueError にする。"""
    y = np.asarray(y, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    if y.shape != pred.shape or y.ndim != 1:
        raise ValueError(f"形状が一致しません: {y.shape} と {pred.shape}")
    if len(y) < 2:
        raise ValueError("相関には 2 行以上が必要です")
    if not (np.isfinite(y).all() and np.isfinite(pred).all()):
        raise ValueError("NaN/Inf を含む入力は採点できません")
    r = float(_unit_centered(y, "label") @ _unit_centered(pred, "予測"))
    if not np.isfinite(r) or abs(r) > 1.0 + 1e-9:
        raise ValueError(f"相関係数が範囲外です: {r}")
    return float(np.clip(r, -1.0, 1.0))
