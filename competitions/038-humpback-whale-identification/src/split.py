"""未知割合をテストに合わせた open-set の検証分割。

- 既知クエリ: 写真のグループが 2 つ以上ある個体の全画像。同じ個体のグループを別々の fold に散らすので、
  どの fold でも、クエリの個体の画像がギャラリーに 1 枚以上残る
- 未知クエリ: new_whale の一部。fold ごとの未知割合を `unknown_share` に合わせる
- クエリにしない行: 1 グループしかない個体、残りの new_whale、同じ写真に違う ID が付いた行
- 内側クエリ: 次の fold のクエリの一部。閾値を決めるためだけに使い、学習にもギャラリーにも入れない
- ギャラリー: 学習に使う既知個体の画像。内側・外側・テストのどのクエリも、同じギャラリーで採点する
  （枚数が違うと最大類似度の分布がずれ、内側で決めた閾値が合わなくなるため）
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

SPLIT_VERSION = "open-set-matched-5f-s42-v2"
SAME_PHOTO = (8, 0.98)  # (知覚ハッシュの最大距離, 白黒小画像の最小相関)
BURST = (4, 0.90)  # 同じ個体に限り、連写とみなす条件
NOT_QUERY = -1


@dataclass(frozen=True)
class Fold:
    """行番号は学習データの行。train と inner と query は互いに重ならない。"""

    train: np.ndarray  # 重みの学習に使える行（new_whale を含む）
    inner: np.ndarray  # 閾値を決めるクエリ
    query: np.ndarray  # 外側の検証クエリ
    n_ids: int

    def gallery(self, label: np.ndarray) -> np.ndarray:
        """個体の学習に使う行。内側・外側・テストのすべてのクエリのギャラリーでもある。"""
        return self.train[label[self.train] < self.n_ids]


def similar_pairs(phash: np.ndarray, thumb: np.ndarray, block: int = 2048) -> np.ndarray:
    """(i, j, 知覚ハッシュの距離, 相関) の一覧（i < j。距離が 8 以下で相関が 0.9 以上のものだけ）。

    小画像が単色だと相関を計算できないので、小画像が完全に同じ組は相関 1 とする。
    """
    flat = thumb.reshape(len(thumb), -1).astype(np.float32)
    flat -= flat.mean(axis=1, keepdims=True)
    flat /= np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-6)
    found: list[np.ndarray] = []
    for start in range(0, len(phash), block):
        part = phash[start : start + block]
        distance = np.bitwise_count(part[:, None] ^ phash[None, :])
        i, j = np.nonzero(distance <= SAME_PHOTO[0])
        keep = i + start < j
        i, j = i[keep], j[keep]
        corr = np.einsum("ij,ij->i", flat[i + start], flat[j])
        # 候補が 0 件のブロックもある。reshape(0, -1) は決まらないので、軸を指定してまとめる
        corr[(thumb[i + start] == thumb[j]).all(axis=tuple(range(1, thumb.ndim)))] = 1
        near = corr >= BURST[1]
        found.append(np.stack([i + start, j, distance[i, j], corr], axis=1)[near])
    return np.concatenate(found)


def photo_groups(pairs: np.ndarray, label: np.ndarray, n_ids: int, sha: np.ndarray) -> np.ndarray:
    """同じ写真か、同じ個体の連写とみなせる行をまとめたグループ番号。pairs は学習行の間だけ使う。

    原本の SHA-256 が同じ行は、見た目の判定に頼らず必ずまとめる。
    """
    n = len(label)
    if len(sha) != n:
        raise ValueError("SHA-256 と行の数が一致しません")
    i, j = pairs[:, 0].astype(np.int64), pairs[:, 1].astype(np.int64)
    inside = (i < n) & (j < n)
    i, j, distance, corr = i[inside], j[inside], pairs[inside, 2], pairs[inside, 3]
    same_id = (label[i] == label[j]) & (label[i] < n_ids)
    link = (distance <= SAME_PHOTO[0]) & (corr >= SAME_PHOTO[1])
    link |= same_id & (distance <= BURST[0]) & (corr >= BURST[1])
    first, same_file = np.unique(sha, return_index=True, return_inverse=True)[1:]
    a, b = np.r_[i[link], np.arange(n)], np.r_[j[link], first[same_file]]
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    return np.asarray(connected_components(graph, directed=False)[1], dtype=np.int64)


def _unknown_count(known: int, share: float) -> int:
    return round(known * share / (1 - share))


def assign_query_folds(
    label: np.ndarray,
    group: np.ndarray,
    n_ids: int,
    *,
    n_folds: int,
    unknown_share: float,
    seed: int,
) -> np.ndarray:
    """各行がクエリになる fold。クエリにしない行は NOT_QUERY。"""
    if not 0 < unknown_share < 1:
        raise ValueError(f"未知割合が不正です: {unknown_share}")
    rng = np.random.default_rng(seed)
    members: dict[int, list[int]] = {}
    for row, g in enumerate(group.tolist()):
        members.setdefault(g, []).append(row)
    by_id: dict[int, list[list[int]]] = {}
    for rows in members.values():
        names = {int(label[r]) for r in rows}
        if len(names) == 1:  # 違う ID の付いた同じ写真はクエリにしない
            by_id.setdefault(names.pop(), []).append(rows)

    fold = np.full(len(label), NOT_QUERY, dtype=np.int64)
    for whale in range(n_ids):
        groups = by_id.get(whale, [])
        if len(groups) < 2:
            continue
        offset = int(rng.integers(n_folds))
        for position, g in enumerate(rng.permutation(len(groups)).tolist()):
            fold[groups[g]] = (offset + position) % n_folds
    # 複数行のグループを割ると件数が合わせにくいので、未知クエリは 1 行だけのグループから取る
    single = np.array([rows[0] for rows in by_id.get(n_ids, []) if len(rows) == 1], np.int64)
    single = rng.permutation(single)
    start = 0
    for k in range(n_folds):
        count = _unknown_count(int((fold == k).sum()), unknown_share)
        if start + count > len(single):
            raise ValueError("new_whale が足りず、未知割合を合わせられません")
        fold[single[start : start + count]] = k
        start += count
    return fold


def build_folds(
    label: np.ndarray,
    group: np.ndarray,
    n_ids: int,
    sha: np.ndarray,
    *,
    n_folds: int = 5,
    unknown_share: float,
    inner_share: float = 0.5,
    seed: int = 42,
) -> tuple[Fold, ...]:
    query_fold = assign_query_folds(
        label, group, n_ids, n_folds=n_folds, unknown_share=unknown_share, seed=seed
    )
    n_groups = int(group.max()) + 1
    folds: list[Fold] = []
    for k in range(n_folds):
        rng = np.random.default_rng([seed, k])
        outside = query_fold != k
        following = query_fold == (k + 1) % n_folds
        known = following & (label < n_ids) & (rng.random(n_groups) < inner_share)[group]
        # 学習側に同じ個体が残らない行は、内側クエリにせず学習に使う
        rest = np.bincount(label[outside & ~known], minlength=n_ids + 1)
        known &= rest[label] > 0
        # 未知は次の fold の未知クエリから、既知の件数に合わせて選ぶ（1 行だけのグループなので割れない）
        unknown = rng.permutation(np.flatnonzero(following & (label == n_ids)))
        unknown = unknown[: _unknown_count(int(known.sum()), unknown_share)]
        inner_rows = np.sort(np.concatenate([np.flatnonzero(known), unknown]))
        is_inner = np.zeros(len(label), dtype=bool)
        is_inner[inner_rows] = True
        folds.append(
            Fold(
                train=np.flatnonzero(outside & ~is_inner),
                inner=inner_rows,
                query=np.flatnonzero(query_fold == k),
                n_ids=n_ids,
            )
        )
    verify_folds(folds, label, group, n_ids, sha)
    return tuple(folds)


def verify_folds(
    folds: list[Fold] | tuple[Fold, ...],
    label: np.ndarray,
    group: np.ndarray,
    n_ids: int,
    sha: np.ndarray,
) -> dict[str, object]:
    """クエリ・内側・学習が、写真のグループでも原本のファイルでも重ならず、正解がギャラリーにあること。"""
    n = len(label)
    asked = np.zeros(n, dtype=np.int64)
    for k, fold in enumerate(folds):
        parts = {"学習": fold.train, "内側": fold.inner, "外側": fold.query}
        rows = np.concatenate(list(parts.values()))
        if not np.array_equal(np.sort(rows), np.arange(n)):
            raise ValueError(f"fold {k}: 学習・内側・外側が、全行をちょうど 1 回ずつ覆いません")
        if any(len(p) == 0 for p in parts.values()):
            raise ValueError(f"fold {k}: 空の区画があります")
        for a, b in (("学習", "内側"), ("学習", "外側"), ("内側", "外側")):
            if len(np.intersect1d(sha[parts[a]], sha[parts[b]])):
                raise ValueError(f"fold {k}: 同じファイルが{a}と{b}に入っています")
            if len(np.intersect1d(group[parts[a]], group[parts[b]])):
                raise ValueError(f"fold {k}: 同じ写真が{a}と{b}に入っています")
        gallery = fold.gallery(label)
        for name in ("内側", "外側"):
            known = label[parts[name]][label[parts[name]] < n_ids]
            if len(np.setdiff1d(known, label[gallery])):
                raise ValueError(f"fold {k}: {name}クエリの個体がギャラリーにありません")
        if len(np.unique(label[gallery])) != n_ids:
            raise ValueError(f"fold {k}: 学習に 1 枚も無い個体があります")
        asked[fold.query] += 1
    if asked.max() > 1:
        raise ValueError("2 つの fold で外側クエリになった行があります")
    return {"queries": int(asked.sum()), "folds": len(folds)}


def check_gallery(label: np.ndarray, rows: np.ndarray, n_ids: int) -> Mapping[str, int]:
    """ギャラリーに new_whale（個体ではないラベル）が無いこと。"""
    if (label[rows] >= n_ids).any() or (label[rows] < 0).any():
        raise ValueError("ギャラリーに new_whale が入っています")
    return {"rows": len(rows), "ids": len(np.unique(label[rows]))}
