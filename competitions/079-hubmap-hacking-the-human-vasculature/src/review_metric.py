"""Open Images の公開仕様に基づく、保存予測の独立採点。"""

from fractions import Fraction

import numpy as np
from metric import Detection


def reference_ap(
    truth: dict[str, list[np.ndarray]], predictions: dict[str, list[Detection]]
) -> float:
    """通常の単一クラスマスク。部分ラベル・group-of・difficult のない場合。"""
    n_truth = sum(map(len, truth.values()))
    if not n_truth:
        return float("nan")
    ordered_scores: list[float] = []
    true_positive: list[bool] = []
    for key, masks in truth.items():
        targets = [set(np.flatnonzero(mask).tolist()) for mask in masks]
        used: set[int] = set()
        rows = predictions[key]
        order = np.argsort([row.confidence for row in rows])[::-1]
        for index in order:
            row = rows[int(index)]
            pixels = set(np.flatnonzero(row.mask).tolist())
            overlaps = [
                Fraction(len(pixels.intersection(target)), len(pixels.union(target)))
                for target in targets
            ]
            best = max(range(len(targets)), key=overlaps.__getitem__, default=-1)
            hit = best != -1 and best not in used and overlaps[best] >= Fraction(3, 5)
            if hit:
                used.add(best)
            ordered_scores.append(row.confidence)
            true_positive.append(hit)
    hits = np.asarray(true_positive)[np.argsort(ordered_scores)[::-1]]
    seen = 0
    precision_by_recall: list[float] = []
    for rank, hit in enumerate(hits, 1):
        if hit:
            seen += 1
            precision_by_recall.append(seen / rank)
        elif seen:
            precision_by_recall[-1] = max(precision_by_recall[-1], seen / rank)
    envelope = 0.0
    area = 0.0
    for precision in reversed(precision_by_recall):
        envelope = max(envelope, precision)
        area += envelope / n_truth
    return area
