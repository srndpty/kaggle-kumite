"""点列から、モデルの入力（画像・系列）を作る。

入力に使うのは点列だけで、ラベル・recognized・国・key_id は受け取らない。どの関数も 1 枚ごとに独立に
計算する（他の行の値に依存しない）。numba で行ごとに並列化してある。
"""

from __future__ import annotations

import numba
import numpy as np
from data import Drawings

IMAGE_MODES = ("shape", "order")
SEQUENCE_FEATURES = 5  # x, y, dx, dy, 線の終わり
RESAMPLED_FEATURES = 7  # x, y, 進む向き 2 つ, 線の順番, 線の中の進み, 描き始め
RESAMPLED_POINTS = 256
RESAMPLED_STEP = 6.0  # 点の間隔（座標の単位）。32×32 の格子の 1 マスは 8
_PAD = 2.0  # 画像の縁の余白（画素）
_RADIUS = 0.7  # 線の半径（画素）


@numba.njit(cache=True, parallel=True, nogil=True)
def _render(
    points: np.ndarray, offsets: np.ndarray, rows: np.ndarray, size: int, order: bool
) -> np.ndarray:
    channels = 3 if order else 1
    out = np.zeros((len(rows), channels, size, size), dtype=np.uint8)
    scale = (size - 1 - 2 * _PAD) / 255.0
    reach = _RADIUS + 0.5
    for i in numba.prange(len(rows)):
        lo, hi = offsets[rows[i]], offsets[rows[i] + 1]
        n_strokes = 0
        for p in range(lo, hi):
            n_strokes += points[p, 2]
        img = out[i]
        stroke = 0
        a = lo
        while a < hi:
            b = a
            while points[b, 2] == 0:
                b += 1
            total = 0.0
            for p in range(a, b):
                dx = float(points[p + 1, 0]) - float(points[p, 0])
                dy = float(points[p + 1, 1]) - float(points[p, 1])
                total += np.sqrt(dx * dx + dy * dy)
            # 線の順番: 最初の線が 1、最後の線が 0.25
            rank = 1.0 if n_strokes == 1 else 1.0 - 0.75 * stroke / (n_strokes - 1)
            walked = 0.0
            for p in range(a, max(b, a + 1)):
                q = min(p + 1, b)
                x0 = points[p, 0] * scale + _PAD
                y0 = points[p, 1] * scale + _PAD
                ex = points[q, 0] * scale + _PAD - x0
                ey = points[q, 1] * scale + _PAD - y0
                sq = ex * ex + ey * ey
                left = max(0, int(np.floor(min(x0, x0 + ex) - reach)))
                right = min(size - 1, int(np.ceil(max(x0, x0 + ex) + reach)))
                top = max(0, int(np.floor(min(y0, y0 + ey) - reach)))
                bottom = min(size - 1, int(np.ceil(max(y0, y0 + ey) + reach)))
                seg = np.sqrt(sq) / scale
                for yy in range(top, bottom + 1):
                    for xx in range(left, right + 1):
                        t = 0.0
                        if sq > 0:
                            t = ((xx - x0) * ex + (yy - y0) * ey) / sq
                            t = min(1.0, max(0.0, t))
                        gx = xx - (x0 + t * ex)
                        gy = yy - (y0 + t * ey)
                        cover = min(1.0, reach - np.sqrt(gx * gx + gy * gy))
                        if cover <= 0:
                            continue
                        ink = np.uint8(cover * 255 + 0.5)
                        if ink < img[0, yy, xx] or ink == 0:
                            continue
                        img[0, yy, xx] = ink
                        if order:
                            # 線の中の進み: 描き始めが 1、描き終わりが 0.25
                            done = (walked + t * seg) / total if total > 0 else 0.0
                            img[1, yy, xx] = np.uint8(cover * rank * 255 + 0.5)
                            img[2, yy, xx] = np.uint8(cover * (1.0 - 0.75 * done) * 255 + 0.5)
                walked += seg
            stroke += 1
            a = b + 1
    return out


def render_images(drawings: Drawings, rows: np.ndarray, size: int, mode: str) -> np.ndarray:
    """(枚数, 3, size, size) の uint8。

    shape: 線の濃さを 3 チャネルに複製する。
    order: 濃さ・線の順番・線の中の進み。0 番目のチャネルは shape と同じ値になる。
    """
    if mode not in IMAGE_MODES:
        raise ValueError(f"未知の描画モードです: {mode!r}")
    image = _render(drawings.points, drawings.offsets, rows, size, mode == "order")
    return np.repeat(image, 3, axis=1) if mode == "shape" else image


@numba.njit(cache=True, parallel=True, nogil=True)
def _sequences(
    points: np.ndarray, offsets: np.ndarray, rows: np.ndarray, max_len: int
) -> tuple[np.ndarray, np.ndarray]:
    out = np.zeros((len(rows), max_len, SEQUENCE_FEATURES), dtype=np.float32)
    lengths = np.zeros(len(rows), dtype=np.int64)
    for i in numba.prange(len(rows)):
        lo = offsets[rows[i]]
        n = min(offsets[rows[i] + 1] - lo, max_len)
        lengths[i] = n
        px, py = 0.0, 0.0
        for j in range(n):
            x, y = points[lo + j, 0] / 255.0, points[lo + j, 1] / 255.0
            out[i, j, 0], out[i, j, 1] = x, y
            if j > 0:
                out[i, j, 2], out[i, j, 3] = x - px, y - py
            out[i, j, 4] = points[lo + j, 2]
            px, py = x, y
    return out, lengths


def build_sequences(
    drawings: Drawings, rows: np.ndarray, max_len: int
) -> tuple[np.ndarray, np.ndarray]:
    """(枚数, max_len, 5) の float32 と実際の長さ。max_len を超える点は後ろを切り捨てる。"""
    return _sequences(drawings.points, drawings.offsets, rows, max_len)


@numba.njit(cache=True, parallel=True, nogil=True)
def _resample(
    points: np.ndarray, offsets: np.ndarray, rows: np.ndarray, max_len: int, min_step: float
) -> tuple[np.ndarray, np.ndarray]:
    out = np.zeros((len(rows), max_len, RESAMPLED_FEATURES), dtype=np.float32)
    lengths = np.zeros(len(rows), dtype=np.int64)
    for i in numba.prange(len(rows)):
        lo, hi = offsets[rows[i]], offsets[rows[i] + 1]
        n_strokes = 0
        ink = 0.0
        for p in range(lo, hi):
            n_strokes += points[p, 2]
            if points[p, 2] == 0:
                dx = float(points[p + 1, 0]) - float(points[p, 0])
                dy = float(points[p + 1, 1]) - float(points[p, 1])
                ink += np.sqrt(dx * dx + dy * dy)
        # 長い絵は間隔を広げて max_len に収める（線ごとに 1 点は必ず置く）
        step = max(min_step, ink / max(1, max_len - n_strokes))
        n = 0
        stroke = 0
        a = lo
        while a < hi and n < max_len:
            b = a
            total = 0.0
            while points[b, 2] == 0:
                dx = float(points[b + 1, 0]) - float(points[b, 0])
                dy = float(points[b + 1, 1]) - float(points[b, 1])
                total += np.sqrt(dx * dx + dy * dy)
                b += 1
            rank = stroke / max(1, n_strokes - 1)
            begin = 0.0  # いまの線分の始点までの長さ
            p = a
            for j in range(int(total / step) + 1):
                if n >= max_len:
                    break
                want = j * step
                ex, ey, seg = 0.0, 0.0, 0.0
                while p < b:
                    ex = float(points[p + 1, 0]) - float(points[p, 0])
                    ey = float(points[p + 1, 1]) - float(points[p, 1])
                    seg = np.sqrt(ex * ex + ey * ey)
                    if begin + seg >= want or p == b - 1:
                        break
                    begin += seg
                    p += 1
                t = min(1.0, (want - begin) / seg) if seg > 0 else 0.0
                out[i, n, 0] = (points[p, 0] + t * ex) / 255.0
                out[i, n, 1] = (points[p, 1] + t * ey) / 255.0
                if seg > 0:
                    out[i, n, 2], out[i, n, 3] = ex / seg, ey / seg
                out[i, n, 4] = rank
                out[i, n, 5] = want / total if total > 0 else 0.0
                out[i, n, 6] = 1.0 if j == 0 else 0.0
                n += 1
            stroke += 1
            a = b + 1
        lengths[i] = n
    return out, lengths


def resample_strokes(drawings: Drawings, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """線の上に等間隔に置いた点の特徴（枚数, RESAMPLED_POINTS, 7）と、実際の点の数。"""
    return _resample(drawings.points, drawings.offsets, rows, RESAMPLED_POINTS, RESAMPLED_STEP)
