"""船単位の RLE と画像平均 F2。"""

from itertools import pairwise

import numpy as np
from scipy.ndimage import label
from scipy.optimize import linear_sum_assignment

from kumite.rle import Mask, parse
from kumite.rle import decode as decode_rle
from kumite.rle import encode as encode_rle

NATIVE = (768, 768)
THRESHOLDS = tuple(i / 100 for i in range(50, 100, 5))


def decode(encoded: str, shape: tuple[int, int] = NATIVE) -> np.ndarray:
    return decode_rle(encoded, shape, order="F")


def encode(mask: np.ndarray) -> str:
    return encode_rle(mask, order="F")


def intersection(a: Mask, b: Mask) -> int:
    integrated = np.r_[0, np.cumsum(b.ends - b.starts)]

    def area_at(x: np.ndarray) -> np.ndarray:
        i = np.searchsorted(b.ends, x, side="right")
        return integrated[i] + np.maximum(0, x - np.r_[b.starts, np.iinfo(np.int64).max][i])

    return int((area_at(a.ends) - area_at(a.starts)).sum())


def instances(encodings: list[str], shape: tuple[int, int] = NATIVE) -> list[Mask]:
    masks = [parse(encoded, shape) for encoded in encodings]
    if any(not mask.area for mask in masks):
        raise ValueError("船の RLE は空にできません")
    if masks:
        starts = np.concatenate([m.starts for m in masks])
        ends = np.concatenate([m.ends for m in masks])
        order = starts.argsort()
        if np.any(ends[order][:-1] > starts[order][1:]):
            raise ValueError("同一画像の船マスクが重複しています")
    return masks


def ious(truth: list[Mask], prediction: list[Mask]) -> np.ndarray:
    overlap = np.empty((len(truth), len(prediction)))
    for i, a in enumerate(truth):
        for j, b in enumerate(prediction):
            common = intersection(a, b)
            overlap[i, j] = common / (a.area + b.area - common)
    return overlap


def matches(overlap: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    valid = overlap > threshold
    # 対応数を優先し、同数なら IoU の合計を最大化する。
    score = np.where(valid, 1 + overlap / (1 + min(overlap.shape)), 0)
    rows, cols = linear_sum_assignment(score, maximize=True)
    keep = valid[rows, cols]
    return rows[keep], cols[keep]


def f2(overlap: np.ndarray) -> float:
    truth, pred = overlap.shape
    if truth + pred == 0:
        return 1.0
    return sum(5 * len(matches(overlap, t)[0]) / (4 * truth + pred) for t in THRESHOLDS) / len(
        THRESHOLDS
    )


def components(mask: np.ndarray, minimum: int = 1) -> list[str]:
    labels = np.empty(mask.shape, dtype=np.int32)
    count = label(mask, structure=np.ones((3, 3), dtype=np.uint8), output=labels)
    if not isinstance(count, int):
        raise TypeError("連結成分数が返されませんでした")
    if count == 0:
        return []
    flat = labels.ravel(order="F")
    edges = np.flatnonzero(np.diff(flat, prepend=0, append=0))
    runs = [
        (int(flat[start]), int(start) + 1, int(end - start))
        for start, end in pairwise(edges)
        if flat[start]
    ]
    sizes = np.bincount(flat, minlength=count + 1)
    parts: dict[int, list[str]] = {}
    for area, start, size in runs:
        if sizes[area] >= minimum:
            parts.setdefault(area, []).append(f"{start} {size}")
    return [" ".join(part) for part in parts.values()]
