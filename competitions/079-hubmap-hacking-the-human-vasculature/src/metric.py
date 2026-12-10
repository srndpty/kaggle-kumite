"""信頼度順の血管インスタンス AP と提出用マスク符号。"""

import base64
import math
import zlib
from dataclasses import dataclass

import numpy as np

IOU_THRESHOLD = 0.60


def encode_bitmap(mask: np.ndarray) -> str:
    if mask.ndim != 2 or mask.dtype != bool or not mask.any():
        raise ValueError("空でない二次元の bool マスクが必要です")
    flat = mask.ravel(order="F")
    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    counts = np.diff(np.r_[0, changes, flat.size]).tolist()
    if flat[0]:
        counts.insert(0, 0)
    payload = bytearray()
    for index, count in enumerate(counts):
        value = count - counts[index - 2] if index > 2 else count
        while True:
            part = value & 31
            value >>= 5
            more = value != (-1 if part & 16 else 0)
            payload.append(48 + part + (32 if more else 0))
            if not more:
                break
    return base64.b64encode(zlib.compress(payload, level=9)).decode("ascii")


def decode_bitmap(encoded: str, shape: tuple[int, int]) -> np.ndarray:
    pixels = math.prod(shape)
    stream = zlib.decompressobj()
    payload = stream.decompress(base64.b64decode(encoded, validate=True), pixels * 2 + 32)
    if not stream.eof or stream.unused_data or stream.unconsumed_tail:
        raise ValueError("不正なマスクの圧縮データ")
    counts: list[int] = []
    value = shift = total = 0
    for byte in payload:
        part = byte - 48
        if not 0 <= part < 64 or shift > pixels.bit_length() + 5:
            raise ValueError("不正なマスクの可変長整数")
        value |= (part & 31) << shift
        shift += 5
        if part & 32:
            continue
        if part & 16:
            value -= 1 << shift
        count = value + counts[-2] if len(counts) > 2 else value
        total += count
        if count < 0 or total > pixels or (counts and count == 0):
            raise ValueError("不正なマスクのラン長")
        counts.append(count)
        value = shift = 0
    if shift or total != pixels or len(counts) < 2:
        raise ValueError("マスクの画素数または領域が不正です")
    ends = np.cumsum(counts)
    flat = np.zeros(pixels, dtype=bool)
    for start, end in zip(ends[::2], ends[1::2], strict=False):
        flat[start:end] = True
    return flat.reshape(shape, order="F")


@dataclass(frozen=True)
class Detection:
    confidence: float
    mask: np.ndarray


@dataclass(frozen=True)
class Match:
    detection: Detection
    target: int | None


def rank_matches(
    truth: dict[str, list[np.ndarray]], predictions: dict[str, list[Detection]]
) -> list[Match]:
    if truth.keys() != predictions.keys():
        raise ValueError("評価タイル ID が一致しません")
    matches = []
    for tile_id, targets in truth.items():
        packed_targets = np.stack([np.packbits(target) for target in targets]) if targets else None
        target_areas = np.asarray([np.count_nonzero(target) for target in targets])
        matched: set[int] = set()
        for detection in sorted(predictions[tile_id], key=lambda item: -item.confidence):
            score = detection.confidence
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError(f"信頼度が範囲外です: {tile_id}")
            mask = detection.mask
            if mask.dtype != bool or mask.ndim != 2 or not mask.any():
                raise ValueError(f"検出マスクが不正です: {tile_id}")
            hit = False
            best = -1
            if packed_targets is not None:
                intersections = np.bitwise_count(packed_targets & np.packbits(mask)).sum(
                    axis=1, dtype=np.int64
                )
                unions = target_areas + np.count_nonzero(mask) - intersections
                ious = intersections / unions
                best = int(np.argmax(ious))
                hit = ious[best] >= IOU_THRESHOLD and best not in matched
            if hit:
                matched.add(best)
            matches.append(Match(detection, best if hit else None))
    return matches


def average_precision(matches: list[Match], positives: int) -> float:
    if positives <= 0:
        raise ValueError("評価集合に正解インスタンスが必要です")
    if not matches:
        return 0.0
    ordered = sorted(matches, key=lambda match: -match.detection.confidence)
    hits = np.asarray([match.target is not None for match in ordered], dtype=bool)
    true_positives = np.cumsum(hits)
    precision = true_positives / np.arange(1, len(hits) + 1)
    interpolated = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.multiply(interpolated, hits).sum() / positives)
