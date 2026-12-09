"""#078 HuBMAP + HPA の評価指標（Mean Dice）・RLE・臓器別閾値探索。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from kumite.rle import decode as rle_decode
from kumite.rle import encode as rle_encode

ORGAN_NAMES: tuple[str, ...] = ("kidney", "largeintestine", "lung", "prostate", "spleen")
DEFAULT_THRESHOLD_GRID: tuple[float, ...] = tuple(
    round(0.20 + 0.05 * i, 2) for i in range(13)
)  # 0.20 .. 0.80


def encode_mask_rle(mask: np.ndarray) -> str:
    """2 次元 bool マスクを 1 始まり列優先（Fortran 順）の RLE 文字列へ変換する。"""
    return rle_encode(np.asarray(mask, dtype=bool), order="F")


def decode_mask_rle(encoded: str, shape: tuple[int, int]) -> np.ndarray:
    """1 始まり列優先（Fortran 順）の RLE 文字列を 2 次元 bool マスクへ復元する。"""
    if not encoded or not encoded.strip():
        return np.zeros(shape, dtype=bool)
    return rle_decode(encoded, shape, order="F")


def dice_coefficient(pred_mask: np.ndarray, true_mask: np.ndarray) -> float:
    """単一画像の二値 Dice 係数を計算する（予測・正解ともに空なら 1.0）。"""
    pred_b = np.asarray(pred_mask, dtype=bool)
    true_b = np.asarray(true_mask, dtype=bool)
    if pred_b.shape != true_b.shape:
        raise ValueError(f"マスク形状が不一致です: pred={pred_b.shape}, true={true_b.shape}")
    pred_sum = int(pred_b.sum())
    true_sum = int(true_b.sum())
    if pred_sum == 0 and true_sum == 0:
        return 1.0
    inter = int(np.logical_and(pred_b, true_b).sum())
    return float((2.0 * inter) / (pred_sum + true_sum))


def per_image_dice_from_probs(
    probs: np.ndarray,
    targets: np.ndarray,
    thresholds: float | np.ndarray,
) -> np.ndarray:
    """確率マップ `(N, H, W)` と二値正解 `(N, H, W)` から画像ごとの Dice 配列 `(N,)` を返す。"""
    probs_arr = np.asarray(probs, dtype=np.float32)
    targets_arr = np.asarray(targets, dtype=bool)
    if probs_arr.ndim != 3 or targets_arr.ndim != 3:
        raise ValueError(
            f"3 次元配列が必要です: probs={probs_arr.shape}, targets={targets_arr.shape}"
        )
    if probs_arr.shape != targets_arr.shape:
        raise ValueError(
            f"配列形状が不一致です: probs={probs_arr.shape}, targets={targets_arr.shape}"
        )
    if not np.all(np.isfinite(probs_arr)):
        raise ValueError("probs に NaN/Inf が含まれています")

    n = probs_arr.shape[0]
    if np.ndim(thresholds) == 0:
        thr_val = float(thresholds)
        if not np.isfinite(thr_val) or thr_val < 0.0 or thr_val > 1.0:
            raise ValueError(f"threshold が非有限または範囲外 [0, 1] です: {thr_val!r}")
        thr_arr = np.full(n, thr_val, dtype=np.float32)
    else:
        thr_arr = np.asarray(thresholds, dtype=np.float32)
        if thr_arr.shape != (n,):
            raise ValueError(f"thresholds の形状が不正です: {thr_arr.shape} != ({n},)")
        if not np.all(np.isfinite(thr_arr)):
            raise ValueError("thresholds に NaN/Inf が含まれています")
        if np.any((thr_arr < 0.0) | (thr_arr > 1.0)):
            raise ValueError("thresholds に範囲外 [0, 1] の値が含まれています")

    scores = np.empty(n, dtype=np.float64)
    for i in range(n):
        pred_b = probs_arr[i] >= thr_arr[i]
        true_b = targets_arr[i]
        pred_sum = int(pred_b.sum())
        true_sum = int(true_b.sum())
        if pred_sum == 0 and true_sum == 0:
            scores[i] = 1.0
        else:
            inter = int(np.logical_and(pred_b, true_b).sum())
            scores[i] = (2.0 * inter) / (pred_sum + true_sum)
    return scores


def mean_dice_from_probs(
    probs: np.ndarray,
    targets: np.ndarray,
    thresholds: float | np.ndarray = 0.5,
) -> float:
    """画像ごとの二値 Dice の平均（公式 Mean Dice）を返す。"""
    scores = per_image_dice_from_probs(probs, targets, thresholds)
    if scores.size == 0:
        raise ValueError("空の配列で Dice は計算できません")
    return float(np.mean(scores))


def organ_breakdown_dice(
    probs: np.ndarray,
    targets: np.ndarray,
    organs: Sequence[str],
    thresholds: float | np.ndarray = 0.5,
) -> dict[str, float]:
    """全体および臓器別の Mean Dice を辞書で返す。"""
    scores = per_image_dice_from_probs(probs, targets, thresholds)
    org_arr = np.asarray(list(organs), dtype=object)
    if org_arr.shape != (scores.size,):
        raise ValueError("organs の長さが probs と一致しません")
    out: dict[str, float] = {"mean_dice": float(np.mean(scores))}
    for organ in ORGAN_NAMES:
        mask = org_arr == organ
        if np.any(mask):
            out[f"dice_{organ}"] = float(np.mean(scores[mask]))
    return out


def thresholds_for_organs(
    organs: Sequence[str], organ_thresholds: Mapping[str, float], default: float = 0.5
) -> np.ndarray:
    """各画像の臓器名に対応する閾値配列 `(N,)` を生成する。"""
    return np.asarray([float(organ_thresholds.get(o, default)) for o in organs], dtype=np.float32)


def fit_organ_thresholds(
    probs: np.ndarray,
    targets: np.ndarray,
    organs: Sequence[str],
    *,
    grid: Sequence[float] = DEFAULT_THRESHOLD_GRID,
    default: float = 0.5,
) -> dict[str, float]:
    """外側学習 fold の予測確率と正解のみを用いて臓器別の最適二値化閾値を求める。"""
    probs_arr = np.asarray(probs, dtype=np.float32)
    targets_arr = np.asarray(targets, dtype=bool)
    org_arr = np.asarray(list(organs), dtype=object)
    if probs_arr.shape[0] != org_arr.size:
        raise ValueError("probs と organs の件数が不一致です")

    fitted: dict[str, float] = {}
    for organ in ORGAN_NAMES:
        idx = np.flatnonzero(org_arr == organ)
        if idx.size == 0:
            fitted[organ] = float(default)
            continue
        sub_p = probs_arr[idx]
        sub_t = targets_arr[idx]
        best_thr = float(default)
        best_score = -1.0
        for thr in grid:
            score = mean_dice_from_probs(sub_p, sub_t, float(thr))
            if score > best_score + 1e-12:
                best_score = score
                best_thr = float(thr)
        fitted[organ] = best_thr
    return fitted


def verify_rle_roundtrip_and_metric() -> dict[str, float]:
    """RLE 列優先ラウンドトリップと Dice 計算の厳密性を合成マスクで検証する不変条件。"""
    # 非対称マスク（行優先と列優先で RLE が確実に異なるパターン）
    mask = np.zeros((7, 9), dtype=bool)
    mask[1:4, 2:5] = True
    mask[5, 0] = True
    mask[0, 8] = True

    encoded = encode_mask_rle(mask)
    decoded = decode_mask_rle(encoded, mask.shape)
    if not np.array_equal(mask, decoded):
        raise ValueError("RLE ラウンドトリップが一致しません")

    # 列優先 (order='F') であることの確認: (5, 0) は 1 始まりインデックス 6 になるはず
    first_token = int(encoded.split()[0])
    if first_token != 6:
        raise ValueError(f"RLE が列優先ではありません: first_token={first_token} (期待値 6)")

    # Dice の境界条件検証
    d_exact = dice_coefficient(mask, mask)
    d_empty = dice_coefficient(np.zeros_like(mask), np.zeros_like(mask))
    d_zero = dice_coefficient(mask, np.zeros_like(mask))
    partial = np.zeros_like(mask)
    partial[1:4, 2:4] = True  # 6 画素一致 / (11 + 6) -> 12 / 17
    d_partial = dice_coefficient(partial, mask)
    expected_partial = 12.0 / 17.0
    if abs(d_exact - 1.0) > 1e-12 or abs(d_empty - 1.0) > 1e-12 or abs(d_zero - 0.0) > 1e-12:
        raise ValueError("Dice の境界条件（完全一致・両空・片空）が不正です")
    if abs(d_partial - expected_partial) > 1e-12:
        raise ValueError(f"Dice 部分一致が不正です: {d_partial} != {expected_partial}")

    return {
        "dice_exact": d_exact,
        "dice_empty": d_empty,
        "dice_partial": d_partial,
    }
