"""このコンペ固有の選定契約。共通ゲートの pooled 選定に追加して、必ず通す。

復元できる割合が train 83%・test 15% と違うので、モデルは「復元できない行」の RMSLE で選ぶ。
全ての学習モデルに同じ復元値の置換を付けると、復元できた行の誤差はどれもほぼ 0 になり、

    置換後の pooled RMSLE = sqrt(復元できない行の割合) × 復元できない行の RMSLE

となる。pooled の順位は復元できない行での順位と一致する。この前提と結論の両方をここで確かめる。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from metric import rmsle_log

MAX_RECOVERED_RMSLE = 1e-6


def weighted_rmsle(recovered: float, remaining: float, recovered_rate: float) -> float:
    """復元できる行の割合を recovered_rate に置き換えた RMSLE（感度分析。test の推定値ではない）。"""
    if not 0 <= recovered_rate <= 1:
        raise ValueError(f"割合が範囲外です: {recovered_rate}")
    return float(np.sqrt(recovered_rate * recovered**2 + (1 - recovered_rate) * remaining**2))


def evaluate_oof(
    y: np.ndarray,
    oof_log: np.ndarray,
    known: np.ndarray,
    folds: np.ndarray,
    test_rates: Mapping[str, float],
) -> dict[str, object]:
    """全候補で保存する評価。known は、その行を検証した fold で復元できたかどうか。"""
    recovered = rmsle_log(y[known], oof_log[known])
    remaining = rmsle_log(y[~known], oof_log[~known])
    by_fold = [~known & (folds == k) for k in range(int(folds.max()) + 1)]
    return {
        "pooled": rmsle_log(y, oof_log),
        "recovered_rows": recovered,
        "unrecovered_rows": remaining,
        "unrecovered_rows_by_fold": [rmsle_log(y[m], oof_log[m]) for m in by_fold],
        "n_unrecovered": int((~known).sum()),
        "weighted": {
            name: weighted_rmsle(recovered, remaining, rate) for name, rate in test_rates.items()
        },
    }


def check_selection_contract(
    y: np.ndarray,
    oof_log: Mapping[str, np.ndarray],
    known: np.ndarray,
    candidates: Sequence[str],
    parents: Mapping[str, str],
    tolerance: float,
    winner: str,
) -> dict[str, object]:
    """共通ゲートの勝者が、復元できない行の RMSLE で選んだモデルと同じことを確かめる。

    parents は「置換後の候補 → 置換前の候補」。tolerance は pooled 尺度の許容差。
    """
    if set(oof_log) != set(candidates):
        raise ValueError("候補と OOF がそろっていません")
    replaced = [c for c in candidates if c in parents]
    learners = [c for c in candidates if c not in parents]
    if sorted(parents[c] for c in replaced) != sorted(learners):
        raise ValueError("全ての学習モデルに、置換後の候補がちょうど 1 つずつ必要です")
    if list(candidates) != replaced + learners:
        raise ValueError("置換後の候補を、置換前の候補より前に並べてください")
    for c in replaced:
        if rmsle_log(y[known], oof_log[c][known]) > MAX_RECOVERED_RMSLE:
            raise ValueError(f"{c}: 復元できた行の誤差が 0 とみなせません")
        if not np.array_equal(oof_log[c][~known], oof_log[parents[c]][~known]):
            raise ValueError(f"{c}: 置換が、復元できない行の予測を変えています")
    remaining = {c: rmsle_log(y[~known], oof_log[c][~known]) for c in replaced}
    remaining_tolerance = tolerance * float(np.sqrt(len(y) / (~known).sum()))
    best = min(remaining.values())
    expected = next(c for c in replaced if remaining[c] - best <= remaining_tolerance)
    if winner != expected:
        raise ValueError(f"ゲートの勝者 {winner} が、復元できない行での勝者 {expected} と違います")
    return {
        "winner": winner,
        "unrecovered_rmsle": remaining,
        "unrecovered_tolerance": remaining_tolerance,
    }
