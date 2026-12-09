"""#087 BirdCLEF 2023 の評価指標（padded cMAP5）とエラー分析用補助集計。"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import average_precision_score


def validate_probabilities(
    y_pred: NDArray[np.floating],
    *,
    expected_shape: tuple[int, int] | None = None,
) -> NDArray[np.float64]:
    """予測確率行列の形状・有限性・値域 [0, 1] を検証する。"""
    arr = np.asarray(y_pred)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D probability array, got shape={arr.shape}")
    if expected_shape is not None and arr.shape != expected_shape:
        raise ValueError(f"Expected shape {expected_shape}, got {arr.shape}")
    arr64 = arr.astype(np.float64, copy=False)
    if not np.all(np.isfinite(arr64)):
        raise ValueError("Predicted probabilities contain NaN or Inf")
    if float(arr64.min()) < 0.0 or float(arr64.max()) > 1.0:
        raise ValueError(
            f"Predicted probabilities out of [0, 1]: min={arr64.min()}, max={arr64.max()}"
        )
    return arr64


def validate_targets(
    y_true: NDArray[np.number],
    *,
    expected_shape: tuple[int, int] | None = None,
) -> NDArray[np.float64]:
    """二値多ラベル正解行列の形状・有限性・値 {0, 1} を検証する。"""
    arr = np.asarray(y_true)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D target array, got shape={arr.shape}")
    if expected_shape is not None and arr.shape != expected_shape:
        raise ValueError(f"Expected target shape {expected_shape}, got {arr.shape}")
    arr64 = arr.astype(np.float64, copy=False)
    if not np.all(np.isfinite(arr64)):
        raise ValueError("Target matrix contains NaN or Inf")
    if not np.all((arr64 == 0.0) | (arr64 == 1.0)):
        raise ValueError("Target matrix must be binary (0 or 1)")
    return arr64


def per_class_padded_ap(
    y_true: NDArray[np.number],
    y_pred: NDArray[np.floating],
    *,
    padding_factor: int = 5,
) -> NDArray[np.float64]:
    """クラス別の padded Average Precision を返す（BirdCLEF 2023 公式仕様）。"""
    if padding_factor < 0:
        raise ValueError(f"padding_factor must be >= 0, got {padding_factor}")
    t = validate_targets(y_true)
    p = validate_probabilities(y_pred, expected_shape=t.shape)
    n_classes = t.shape[1]
    if n_classes == 0:
        raise ValueError("Target matrix must have at least one class")

    if padding_factor > 0:
        pad = np.ones((padding_factor, n_classes), dtype=np.float64)
        padded_true = np.vstack([t, pad])
        padded_pred = np.vstack([p, pad])
    else:
        padded_true = t
        padded_pred = p

    scores = np.empty(n_classes, dtype=np.float64)
    for idx in range(n_classes):
        col_true = padded_true[:, idx]
        if float(col_true.sum()) == 0.0:
            raise ValueError(f"Class index {idx} has zero positives with padding_factor=0")
        scores[idx] = float(average_precision_score(col_true, padded_pred[:, idx]))
    return scores


def padded_cmap(
    y_true: NDArray[np.number],
    y_pred: NDArray[np.floating],
    *,
    padding_factor: int = 5,
) -> float:
    """BirdCLEF 2023 公式指標: padded macro-averaged Class-wise Average Precision。"""
    return float(np.mean(per_class_padded_ap(y_true, y_pred, padding_factor=padding_factor)))


def verify_padded_cmap5_exact() -> dict[str, float]:
    """公式 padded cMAP5 の既知小規模ケースによる不変条件検査。"""
    # 2サンプル・2クラス、padding_factor=5 の手計算可能なケース
    y_true = np.array([[1, 0], [0, 1]], dtype=np.int8)
    y_pred_perfect = np.array([[0.9, 0.1], [0.1, 0.9]], dtype=np.float64)
    perfect = padded_cmap(y_true, y_pred_perfect, padding_factor=5)
    if not np.isclose(perfect, 1.0, atol=1e-12):
        raise AssertionError(f"Expected perfect padded cMAP5 == 1.0, got {perfect}")

    # クラス0: pad(5件, y=1, s=1.0), row0(y=1, s=0.2), row1(y=0, s=0.8)
    # 降順順位: 1..5(y=1, prec=1.0), 6(y=0), 7(y=1, prec=6/7)
    # AP = (5 * 1.0 + 6/7) / 6 = (41/7) / 6 = 41/42
    y_pred_inverted = np.array([[0.2, 0.8], [0.8, 0.2]], dtype=np.float64)
    inverted = padded_cmap(y_true, y_pred_inverted, padding_factor=5)
    expected_inverted = 41.0 / 42.0
    if not np.isclose(inverted, expected_inverted, atol=1e-12):
        raise AssertionError(
            f"Expected inverted padded cMAP5 == {expected_inverted}, got {inverted}"
        )

    return {
        "perfect_score": perfect,
        "inverted_score": inverted,
        "expected_inverted_score": expected_inverted,
    }


def group_bootstrap_padded_cmap_diff(
    y_true: NDArray[np.number],
    pred_a: NDArray[np.floating],
    pred_b: NDArray[np.floating],
    groups: Sequence[str] | NDArray[np.str_],
    *,
    padding_factor: int = 5,
    n_resamples: int = 200,
    seed: int = 42,
) -> dict[str, float]:
    """録音者グループ単位のブロック bootstrap で (B - A) の padded cMAP5 差を推定する。"""
    t = validate_targets(y_true)
    pa = validate_probabilities(pred_a, expected_shape=t.shape)
    pb = validate_probabilities(pred_b, expected_shape=t.shape)
    group_arr = np.asarray(groups)
    if len(group_arr) != t.shape[0]:
        raise ValueError(f"groups length {len(group_arr)} != n_rows {t.shape[0]}")
    unique_groups = np.unique(group_arr)
    group_to_indices = [np.flatnonzero(group_arr == g) for g in unique_groups]
    rng = np.random.default_rng(seed)

    diffs = np.empty(n_resamples, dtype=np.float64)
    n_groups = len(group_to_indices)
    for idx in range(n_resamples):
        sampled = rng.integers(0, n_groups, size=n_groups)
        row_idx = np.concatenate([group_to_indices[int(g)] for g in sampled])
        score_a = padded_cmap(t[row_idx], pa[row_idx], padding_factor=padding_factor)
        score_b = padded_cmap(t[row_idx], pb[row_idx], padding_factor=padding_factor)
        diffs[idx] = score_b - score_a

    observed = padded_cmap(t, pb, padding_factor=padding_factor) - padded_cmap(
        t, pa, padding_factor=padding_factor
    )
    return {
        "observed_diff": float(observed),
        "mean_diff": float(np.mean(diffs)),
        "std_diff": float(np.std(diffs, ddof=1)) if n_resamples > 1 else 0.0,
        "ci_low_95": float(np.quantile(diffs, 0.025)),
        "ci_high_95": float(np.quantile(diffs, 0.975)),
        "p_positive": float(np.mean(diffs > 0.0)),
    }
