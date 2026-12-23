"""MAP@3（正解は 1 枚につき 1 つ）と、確率から上位 3 候補を選ぶ規則。"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from kumite.ranking import average_precision

TOP_K = 3


def check_probabilities(prob: np.ndarray, n_rows: int, n_classes: int) -> dict[str, object]:
    """上位候補へ変換する前の確率を検査する（順位にすると NaN や範囲外が見えなくなるため）。"""
    if prob.shape != (n_rows, n_classes) or prob.dtype != np.float32:
        raise ValueError(f"確率の形か dtype が不正です（{prob.shape}, {prob.dtype}）")
    if not np.isfinite(prob).all():
        raise ValueError("確率に NaN または Inf があります")
    low, high = float(prob.min()), float(prob.max())
    if low < 0 or high > 1:
        raise ValueError(f"確率が 0〜1 の範囲外です（{low}〜{high}）")
    gap = float(np.abs(prob.sum(axis=1, dtype=np.float64) - 1).max())
    if gap > 1e-4:
        raise ValueError(f"行ごとの確率の和が 1 ではありません（最大のずれ {gap:.2e}）")
    return {"rows": n_rows, "min": low, "max": high, "max_sum_gap": gap}


def average(parts: Sequence[np.ndarray]) -> np.ndarray:
    """確率の等重み平均。平均すると異常値どうしが打ち消し合うので、入力を 1 つずつ検査してから平均する。"""
    total = np.zeros(parts[0].shape, dtype=np.float64)
    for part in parts:
        check_probabilities(part, *parts[0].shape)
        total += part
    return (total / len(parts)).astype(np.float32)


def top_classes(prob: np.ndarray, k: int = TOP_K) -> np.ndarray:
    """確率の大きい順に k 個のクラス番号。同じ確率なら番号の小さいほうを先にする。"""
    return np.argsort(-prob, axis=1, kind="stable")[:, :k]


def row_ap3(label: np.ndarray, top: np.ndarray) -> np.ndarray:
    """1 枚ごとの AP@3（1 位で当たれば 1、2 位 1/2、3 位 1/3、圏外 0）。"""
    if top.shape != (len(label), TOP_K):
        raise ValueError(f"候補の形が不正です（{top.shape}）")
    ordered = np.sort(top, axis=1)
    if (ordered[:, 1:] == ordered[:, :-1]).any():
        raise ValueError("同じクラスを 2 回以上候補にしています")
    hits = top == label[:, None]
    return average_precision(hits, np.ones(len(label), dtype=np.int64))


def map3(label: np.ndarray, prob: np.ndarray) -> float:
    """確率を検査してから採点する。順位は NaN があっても作れてしまうため。"""
    check_probabilities(prob, len(label), prob.shape[1])
    return float(row_ap3(label, top_classes(prob)).mean())
