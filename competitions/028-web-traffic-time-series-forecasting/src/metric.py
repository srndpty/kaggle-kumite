"""公式指標: SMAPE（対称平均絶対パーセント誤差、0〜200、小さいほど良い）。

    SMAPE = 200 / n * Σ |F - A| / (|A| + |F|)

実値 A と予測 F がともに 0 のセルは誤差 0 とする（公式の評価説明）。全 0 の公式サンプル提出が
197.0216 になったことは、「A > 0 のセルは 200、A = 0 のセルは 0」と整合する（P0）。

CV の正解は train_2.csv の値で、NaN（未計測）のセルがある。NaN の正解セルは採点しない（`pooled_smape`）。
"""

from __future__ import annotations

import numpy as np


def smape_terms(actual: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """セルごとの 200 * |F - A| / (|A| + |F|)。A = F = 0 のセルは 0。

    形状が揃わない入力、NaN/Inf、負の値は ValueError にする（訪問数は非負）。
    """
    a = np.asarray(actual, dtype=np.float64)
    f = np.asarray(pred, dtype=np.float64)
    if a.shape != f.shape:
        raise ValueError(f"形状が一致しません: {a.shape} と {f.shape}")
    if not (np.isfinite(a).all() and np.isfinite(f).all()):
        raise ValueError("NaN/Inf があります")
    if (a < 0).any() or (f < 0).any():
        raise ValueError("負の値があります")
    # 大きい方で割ってから比を取る（|A| + |F| を直接足すと、有限の入力でも桁あふれしうる）
    scale = np.maximum(a, f)
    out = np.zeros_like(a)
    nz = scale > 0
    an, fn = a[nz] / scale[nz], f[nz] / scale[nz]
    out[nz] = 200.0 * np.abs(fn - an) / (an + fn)
    return out


def smape(actual: np.ndarray, pred: np.ndarray) -> float:
    """全セルを等しい重みで平均した SMAPE。"""
    terms = smape_terms(actual, pred)
    if terms.size == 0:
        raise ValueError("採点対象のセルがありません")
    return float(terms.mean())


def pooled_smape(actual: np.ndarray, pred: np.ndarray) -> float:
    """正解が NaN でないセルだけを等しい重みで平均した SMAPE（CV の主指標）。

    採点対象セルの予測に NaN/Inf があれば ValueError にする。
    """
    a = np.asarray(actual, dtype=np.float64)
    f = np.asarray(pred, dtype=np.float64)
    if a.shape != f.shape:
        raise ValueError(f"形状が一致しません: {a.shape} と {f.shape}")
    mask = ~np.isnan(a)
    return smape(a[mask], f[mask])
