"""未知の個体がありうる検索（open-set）の順位付けと採点。1 クエリの正解は 1 つ。

個体は 0 〜 n_ids-1 の番号、未知は n_ids で表す。候補が足りない欄は EMPTY で埋める。
"""

import math

import numpy as np

EMPTY = -1


def single_truth_ap(truth: np.ndarray, ranked: np.ndarray) -> np.ndarray:
    """クエリごとの AP@k。正解が r 位（1 始まり）なら 1/r、圏外なら 0。"""
    if ranked.ndim != 2 or truth.shape != (len(ranked),):
        raise ValueError(f"正解と順位の形が合いません（{truth.shape}, {ranked.shape}）")
    if (truth < 0).any():
        raise ValueError("正解の番号が負です")
    ordered = np.sort(ranked, axis=1)
    if ((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] != EMPTY)).any():
        raise ValueError("同じ候補が 2 回以上入っています")
    hits = ranked == truth[:, None]
    return np.where(hits.any(axis=1), 1.0 / (hits.argmax(axis=1) + 1), 0.0)


def max_similarity_by_id(
    queries: np.ndarray, gallery: np.ndarray, gallery_ids: np.ndarray, n_ids: int
) -> np.ndarray:
    """(クエリ, 個体) の最大の内積。ギャラリーに画像の無い個体は -inf。"""
    if len(gallery) == 0 or gallery_ids.shape != (len(gallery),):
        raise ValueError("ギャラリーが空か、個体番号の数が一致しません")
    if gallery_ids.min() < 0 or gallery_ids.max() >= n_ids:
        raise ValueError("ギャラリーに、個体ではない番号（未知など）が入っています")
    order = np.argsort(gallery_ids, kind="stable")
    ids = gallery_ids[order]
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    scores = np.full((len(queries), n_ids), -np.inf, dtype=np.float32)
    scores[:, ids[starts]] = np.maximum.reduceat(queries @ gallery[order].T, starts, axis=1)
    return scores


def mean_vector_by_id(
    gallery: np.ndarray, gallery_ids: np.ndarray, n_ids: int
) -> tuple[np.ndarray, np.ndarray]:
    """個体ごとの平均ベクトル（長さ 1 に正規化）と、その個体番号。画像の無い個体は含めない。"""
    if gallery_ids.shape != (len(gallery),) or len(gallery) == 0:
        raise ValueError("ギャラリーが空か、個体番号の数が一致しません")
    if gallery_ids.min() < 0 or gallery_ids.max() >= n_ids:
        raise ValueError("ギャラリーに、個体ではない番号（未知など）が入っています")
    total = np.zeros((n_ids, gallery.shape[1]), dtype=np.float64)
    np.add.at(total, gallery_ids, gallery)
    present = np.unique(gallery_ids)
    norm = np.linalg.norm(total[present], axis=1, keepdims=True)
    if (norm < 1e-12).any():
        raise ValueError("平均ベクトルの長さが 0 の個体があります")
    return (total[present] / norm).astype(np.float32), present


def top_ids(scores: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """点数の高い順に k 個体の (番号, 点数)。同点は番号の小さいほうが先。-inf の個体は EMPTY。"""
    if np.isnan(scores).any() or np.isposinf(scores).any():
        raise ValueError("点数に NaN または +Inf があります")
    if not 1 <= k <= scores.shape[1]:
        raise ValueError(f"k が不正です: {k}")
    order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    values = np.take_along_axis(scores, order, axis=1)
    return np.where(np.isfinite(values), order, EMPTY).astype(np.int64), values


def insert_unknown(
    ids: np.ndarray, scores: np.ndarray, threshold: float, unknown: int
) -> np.ndarray:
    """点数が閾値以上の候補の直後に未知を入れ、元と同じ個数で切る。

    scores は降順。閾値と同点の候補は未知より前に残す。全候補が閾値以上なら未知は入らない。
    """
    if ids.shape != scores.shape or ids.ndim != 2:
        raise ValueError("候補と点数の形が一致しません")
    if not np.isfinite(threshold):
        raise ValueError("閾値が有限ではありません")
    if np.isnan(scores).any() or (scores[:, 1:] > scores[:, :-1]).any():
        raise ValueError("点数が降順ではないか、NaN があります")
    n, k = ids.shape
    position = np.asarray((scores >= threshold).sum(axis=1))[:, None]
    column = np.arange(k, dtype=np.int64)[None, :]
    shifted = np.concatenate([np.full((n, 1), EMPTY, dtype=ids.dtype), ids[:, :-1]], axis=1)
    return np.where(column < position, ids, np.where(column == position, unknown, shifted))


def fit_unknown_threshold(
    truth: np.ndarray, ids: np.ndarray, scores: np.ndarray, unknown: int
) -> tuple[float, float]:
    """MAP が最大になる (閾値, MAP)。同点なら低い閾値を採る。

    未知の位置が変わるのは、閾値がどれかの候補（1 位に限らない）の点数をまたぐときだけなので、
    「全候補より上」と全候補の点数を調べれば、すべての閾値を調べたことになる。
    最小の点数では有限の候補がすべて未知より前に残るので、それより低い閾値は調べなくてよい。
    AP の増減は、丸めで同点が崩れないように 1〜k の最小公倍数を掛けた整数で足す。
    """
    if len(truth) == 0:
        raise ValueError("閾値を決めるクエリがありません")
    n, k = ids.shape
    unit = math.lcm(*range(1, k + 1))
    # gain[:, p] は、未知より前に残す候補が p 個のときの AP（整数倍）
    gain = np.empty((n, k + 1), dtype=np.int64)
    for p in range(k + 1):
        row = np.full((n, k), np.inf, dtype=np.float32)
        row[:, p:] = -np.inf
        gain[:, p] = np.rint(unit * single_truth_ap(truth, insert_unknown(ids, row, 0.0, unknown)))
    insert_unknown(ids, scores, 0.0, unknown)  # 本物の点数の形・降順・NaN を検査する
    finite = np.isfinite(scores)
    if not finite.any():
        raise ValueError("有限の点数がありません")
    values = scores[finite]
    order = np.argsort(-values, kind="stable")
    values = values[order]
    totals = gain[:, 0].sum() + np.cumsum((gain[:, 1:] - gain[:, :-1])[finite][order])
    last = np.flatnonzero(np.r_[values[1:] != values[:-1], True])  # 同じ点数はまとめて動かす
    above = np.nextafter(values[0], np.array(np.inf, dtype=values.dtype))
    grid = np.r_[above, values[last]]
    total = np.r_[gain[:, 0].sum(), totals[last]]
    best = int(np.flatnonzero(total == total.max())[-1])  # grid は降順なので、最後が最も低い
    return float(grid[best]), float(total[best] / (unit * n))
