"""2バンドの完全一致と、回転・反転を許す高相関の画像対を検出する。"""

from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from threadpoolctl import threadpool_limits

from kumite.provenance import array_sha256

Pair = tuple[int, int]
SCREEN = 0.96
THRESHOLD = 0.95


def normalized(images: np.ndarray) -> np.ndarray:
    centered = images - images.mean(axis=(-2, -1), keepdims=True, dtype=np.float64)
    length = np.sqrt((centered**2).sum(axis=(-2, -1), keepdims=True))
    # 定数バンドは相関を定義せず、完全一致だけを別に扱う。
    return centered / np.where(length == 0, 1, length)


def pairs(images: np.ndarray) -> tuple[set[Pair], set[Pair]]:
    if images.ndim != 4 or images.shape[1:] != (2, 75, 75) or not np.isfinite(images).all():
        raise ValueError("2バンド画像が不正")
    n = len(images)
    buckets: dict[str, list[int]] = defaultdict(list)
    for i, image in enumerate(images):
        buckets[array_sha256(image)].append(i)
    exact = {pair for indices in buckets.values() for pair in combinations(indices, 2)}
    small = normalized(images.reshape(n, 2, 15, 5, 15, 5).mean(axis=(3, 5), dtype=np.float64))
    base = small.reshape(n, -1)
    near: set[Pair] = set()
    with threadpool_limits(limits=6, user_api="blas"):
        for flip in (False, True):
            for k in range(4):
                view = np.rot90(small[..., ::-1] if flip else small, k, axes=(-2, -1))
                query = np.ascontiguousarray(view.reshape(n, -1))
                for pos in range(0, n, 512):
                    # 下三角と対角を除外。粗い2バンド平均相関で全対を絞る。
                    block = base[pos : pos + 512] @ query[pos:].T
                    a, b = np.nonzero(np.triu(block >= 2 * SCREEN, k=1))
                    for i, j in zip((a + pos).tolist(), (b + pos).tolist(), strict=True):
                        if (i, j) in exact or (i, j) in near:
                            continue
                        left, right = normalized(images[[i, j]])
                        rotated = np.rot90(right[..., ::-1] if flip else right, k, axes=(-2, -1))
                        if np.all((left * rotated).sum(axis=(-2, -1)) >= THRESHOLD):
                            near.add((i, j))
    return exact, near


def components(n: int, edges: set[Pair]) -> np.ndarray:
    if any(not 0 <= i < j < n for i, j in edges):
        raise ValueError("画像対の範囲が不正")
    src = [i for i, _ in edges]
    dst = [j for _, j in edges]
    graph = coo_matrix((np.ones(len(edges)), (src, dst)), shape=(n, n))
    return connected_components(graph, directed=False, return_labels=True)[1].astype(np.int64)
