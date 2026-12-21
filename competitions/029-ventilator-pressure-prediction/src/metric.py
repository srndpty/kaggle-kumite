"""公式指標: 吸気区間（u_out == 0）の行だけで取った pressure の平均絶対誤差。

u_out == 1 の行は採点されない。全行の MAE と混同しないよう、マスクを必須の引数にする。
"""

from __future__ import annotations

import numpy as np


def inspiratory_mask(u_out: np.ndarray) -> np.ndarray:
    """採点対象（u_out == 0）の真偽配列。"""
    if not np.isin(u_out, (0, 1)).all():
        raise ValueError("u_out が 0/1 以外の値を含みます")
    return u_out == 0


def masked_mae(y: np.ndarray, pred: np.ndarray, u_out: np.ndarray) -> float:
    """u_out == 0 の要素だけの MAE。形状が揃わない入力や NaN/Inf は ValueError にする。"""
    y = np.asarray(y, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    if y.shape != pred.shape or y.shape != u_out.shape:
        raise ValueError(f"形状が一致しません: {y.shape}, {pred.shape}, {u_out.shape}")
    mask = inspiratory_mask(u_out)
    if not mask.any():
        raise ValueError("採点対象の行がありません")
    if not (np.isfinite(y[mask]).all() and np.isfinite(pred[mask]).all()):
        raise ValueError("採点対象に NaN/Inf があります")
    return float(np.abs(y[mask] - pred[mask]).mean())


def scored_target(pressure: np.ndarray, u_out: np.ndarray) -> np.ndarray:
    """採点対象外（u_out == 1）を NaN にした pressure。CV の採点（`pooled_mae`）に渡す正解。"""
    return np.where(inspiratory_mask(u_out), pressure, np.nan)


def pooled_mae(y_scored: np.ndarray, pred: np.ndarray) -> float:
    """`scored_target` の非 NaN 要素（採点対象の全時刻）を等しい重みで平均した MAE。

    モデル選定の主指標（pooled OOF masked MAE）。breath ごと・fold ごとの MAE の単純平均とは、
    breath ごとの吸気時刻数（25〜32）が違うため一致しない。fold ごとの値は安定性の確認にだけ使う。
    """
    if y_scored.shape != pred.shape:
        raise ValueError(f"形状が一致しません: {y_scored.shape} と {pred.shape}")
    mask = np.isfinite(y_scored)
    if not mask.any():
        raise ValueError("採点対象の要素がありません")
    if not np.isfinite(pred[mask]).all():
        raise ValueError("採点対象の予測に NaN/Inf があります")
    return float(np.abs(y_scored[mask] - pred[mask]).mean())
