"""工程時刻による分割と二値予測の評価。"""

import numpy as np
from sklearn.metrics import matthews_corrcoef

from kumite.crossfit import Split

SPLIT_VERSION = "time-purged-v1"


def time_splits(start: np.ndarray, end: np.ndarray, y: np.ndarray, rows: np.ndarray) -> list[Split]:
    if (np.isfinite(start) != np.isfinite(end)).any() or (end < start).any():
        raise ValueError("工程時刻の開始・終了が不正です")
    eligible = rows[np.isfinite(start[rows])]
    ordered = np.sort(start[eligible])
    if len(ordered) < 5:
        raise ValueError("時系列分割に必要な部品数がありません")
    edges = [float(ordered[len(ordered) * n // 5]) for n in (2, 3, 4)]
    splits: list[Split] = []
    for lower, upper in zip(edges, [*edges[1:], np.inf], strict=True):
        train = eligible[end[eligible] < lower]
        valid = eligible[(start[eligible] >= lower) & (start[eligible] < upper)]
        if min(len(np.unique(y[train])), len(np.unique(y[valid]))) != 2:
            raise ValueError(f"各学習・検証期間に両クラスが必要です: {lower}, {upper}")
        splits.append((train, valid))
    return splits


def validate_probability(prob: np.ndarray) -> None:
    if prob.ndim != 1 or not np.isfinite(prob).all() or ((prob < 0) | (prob > 1)).any():
        raise ValueError("確率は有限の一次元配列で範囲は [0, 1] です")


def mcc(y: np.ndarray, predicted: np.ndarray) -> float:
    if not np.isin(predicted, [0, 1]).all():
        raise ValueError("MCC の予測は二値である必要があります")
    return float(matthews_corrcoef(y, predicted))


def best_threshold(y: np.ndarray, prob: np.ndarray) -> float:
    """同じスコアをまとめ、降順の累積混同行列で全判定境界を評価する。"""
    validate_probability(prob)
    if len(y) != len(prob) or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("閾値推定には確率と同数で両クラスを含むラベルが必要です")
    scores = prob.astype(np.float64)
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    stops = np.r_[np.flatnonzero(sorted_scores[:-1] != sorted_scores[1:]), len(y) - 1]
    tp = np.cumsum(y[order], dtype=np.float64)[stops]
    predicted_positive = stops.astype(np.float64) + 1
    positives = float(y.sum())
    negatives = len(y) - positives
    denominator = np.sqrt(
        predicted_positive * positives * negatives * (len(y) - predicted_positive)
    )
    scores = np.divide(
        tp * len(y) - predicted_positive * positives,
        denominator,
        out=np.zeros_like(tp),
        where=denominator > 0,
    )
    best = int(np.argmax(scores))
    if scores[best] <= 0:
        return float(np.nextafter(sorted_scores[0], np.inf))
    return float(sorted_scores[stops[best]])


def period_diagnostics(y: np.ndarray, predicted: np.ndarray) -> dict[str, object]:
    tn, fp, fn, tp = np.bincount(2 * y + predicted, minlength=4).tolist()
    return {
        "rows": len(y),
        "positives": int(y.sum()),
        "predicted_positive_rate": float(predicted.mean()),
        "mcc": mcc(y, predicted),
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }
