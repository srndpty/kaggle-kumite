"""断片単位の分割と、インク予測の採点・タイル結合。"""

from collections.abc import Iterable, Iterator

import numpy as np

from kumite.rle import encode

TILE_SIZE = 256
STRIDE = 128
THRESHOLD = 0.5
SEED = 42


def tile_windows(
    shape: tuple[int, int], *, size: int = TILE_SIZE, stride: int = STRIDE
) -> Iterator[tuple[int, int, int, int]]:
    height, width = shape
    if min(shape) < 1 or not 0 < stride <= size:
        raise ValueError("タイルの形状・サイズ・ストライドが不正です")
    for y in range(0, max(1, height - size + stride), stride):
        for x in range(0, max(1, width - size + stride), stride):
            yield (y, x, min(y + size, height), min(x + size, width))


def _validate_probability(probability: np.ndarray) -> None:
    if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
        raise ValueError("予測確率が非有限または範囲外です")


def stitch(
    valid: np.ndarray,
    predictions: Iterable[tuple[tuple[int, int, int, int], np.ndarray]],
    *,
    size: int = TILE_SIZE,
    stride: int = STRIDE,
) -> np.ndarray:
    if valid.ndim != 2 or valid.dtype != np.bool_ or not valid.any():
        raise ValueError("有効領域のマスクが不正です")
    total = np.zeros(valid.shape, dtype=np.float32)
    count = np.zeros(valid.shape, dtype=np.uint32)
    remaining = set(tile_windows(valid.shape, size=size, stride=stride))
    for window, probability in predictions:
        if window not in remaining:
            raise ValueError(f"タイル座標が不正または重複しています: {window}")
        remaining.remove(window)
        y, x, bottom, right = window
        if probability.shape != (bottom - y, right - x):
            raise ValueError(f"タイル予測の形状が不正です: {window}")
        _validate_probability(probability)
        total[y:bottom, x:right] += probability
        count[y:bottom, x:right] += 1
    if np.any(valid & (count == 0)):
        raise ValueError("有効画素に未被覆があります")
    for y, x, bottom, right in sorted(remaining):
        if valid[y:bottom, x:right].any():
            raise ValueError(f"有効領域を含む期待タイルが欠落しています: {(y, x, bottom, right)}")
    np.divide(total, count, out=total, where=valid)
    total[~valid] = 0
    return total


def prediction_mask(probability: np.ndarray, valid: np.ndarray) -> np.ndarray:
    if valid.ndim != 2 or valid.dtype != np.bool_ or probability.shape != valid.shape:
        raise ValueError("予測と有効領域の形状が不正です")
    if not valid.any():
        raise ValueError("有効領域が空です")
    _validate_probability(probability)
    return (probability >= THRESHOLD) & valid


def score(probability: np.ndarray, truth: np.ndarray, valid: np.ndarray) -> float:
    predicted = prediction_mask(probability, valid)
    if truth.shape != valid.shape or truth.dtype != np.bool_:
        raise ValueError("教師マスクの形状または dtype が不正です")
    positive = truth & valid
    tp = np.count_nonzero(predicted & positive)
    denominator = np.count_nonzero(positive) + 4 * np.count_nonzero(predicted)
    return 5 * tp / denominator if denominator else 0.0


def encode_prediction(probability: np.ndarray, valid: np.ndarray) -> str:
    return encode(prediction_mask(probability, valid), order="C")
