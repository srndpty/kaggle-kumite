"""匿名の列と行に隠れた時系列構造を、特徴量だけから復元する。

仮定: 列の一部は「系列 × 時刻」の窓で、同じ顧客の別の行は、同じ系列を k 時刻ずらした窓になっている。
このとき行 a の時刻 p の値は、行 b の時刻 p + k の値と完全に一致する。

このモジュールの関数は target を引数に取らない。時間の向きは特徴量だけでは決まらないので、`order` の
左右には意味を持たせない（向きは `target_link.py` が学習行の target から決める）。
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components

MAX_VALUE_CELLS = 80  # これより多くのセルに出る値は、偶然の一致が多いので候補探しに使わない
MIN_SHARED = 8  # 行対が共有する値の種類の下限
SEED_OVERLAP = 0.85  # 最初に 1 歩の遷移を決める行対の、値の一致率の下限
VOTE_OVERLAP = 0.5  # ずれ幅を推定して遷移に投票する行対の、値の一致率の下限
MIN_SEED_VOTES = 10
MIN_EDGE_VOTES = 3
MIN_LINK_NONZERO = 5  # 完全一致で行をつなぐとき、重なる部分に必要な非ゼロのセル数


@dataclass(frozen=True)
class Structure:
    order: np.ndarray  # (n_series, width) 列番号。各行が 1 系列で、隣が 1 時刻違い
    # (n_link, 3) = (a, b, k)。x[a, order[:, p]] == x[b, order[:, p + k]] が重なる全セルで成り立つ
    links: np.ndarray
    chain: np.ndarray  # (n_row,) links の連結成分の番号

    @property
    def width(self) -> int:
        return self.order.shape[1]


def on_cent_rows(x: np.ndarray) -> np.ndarray:
    """全ての値が小数 2 桁以内の行。"""
    return (np.round(x, 2) == x).all(axis=1)


class _RowValues:
    """行ごとの非ゼロ値の種類と、その行に 1 回だけ出る値の列番号。"""

    def __init__(self, x: np.ndarray) -> None:
        self.row, self.col = np.nonzero(x)
        uniq, self.value = np.unique(x[self.row, self.col], return_inverse=True)
        self.n_value = len(uniq)
        shape = (len(x), self.n_value)
        key, first, count = np.unique(
            self.row.astype(np.int64) * self.n_value + self.value,
            return_index=True,
            return_counts=True,
        )
        kr, kv = key // self.n_value, key % self.n_value
        self.has = csr_matrix((np.ones(len(key), np.int32), (kr, kv)), shape=shape)
        once = count == 1
        self.once = csr_matrix((self.col[first[once]] + 1, (kr[once], kv[once])), shape=shape)

    def overlap(self, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """行対が共有する値の種類の数と、種類の多い側に対する割合。"""
        shared = np.zeros(len(a), dtype=np.int64)
        for s in range(0, len(a), 20_000):
            t = slice(s, s + 20_000)
            shared[t] = np.asarray(self.has[a[t]].multiply(self.has[b[t]]).sum(axis=1)).ravel()
        kinds = np.diff(self.has.indptr)
        return shared, shared / np.maximum(kinds[a], kinds[b])

    def transitions(
        self, a: np.ndarray, b: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """両方の行に 1 回ずつ出る値の (行対の番号, a 側の列, b 側の列)。"""
        left = csr_matrix(self.once[a].multiply(self.once[b] > 0))
        right = csr_matrix(self.once[b].multiply(self.once[a] > 0))
        left.sort_indices()
        right.sort_indices()
        pair = np.repeat(np.arange(len(a)), np.diff(left.indptr))
        return pair, left.data - 1, right.data - 1


def _candidate_pairs(rv: _RowValues, n_row: int) -> tuple[np.ndarray, np.ndarray]:
    """珍しい値を MIN_SHARED 種類以上共有する行対。"""
    by_value = np.argsort(rv.value, kind="stable")
    row = rv.row[by_value]
    count = np.bincount(rv.value, minlength=rv.n_value)
    start = np.concatenate([[0], np.cumsum(count)[:-1]])
    keys: list[np.ndarray] = [np.zeros(0, dtype=np.int64)]
    for v in np.flatnonzero((count >= 2) & (count <= MAX_VALUE_CELLS)):
        rows = np.unique(row[start[v] : start[v] + count[v]]).astype(np.int64)
        i, j = np.triu_indices(len(rows), 1)
        keys.append(rows[i] * n_row + rows[j])
    pair, shared = np.unique(np.concatenate(keys), return_counts=True)
    pair = pair[shared >= MIN_SHARED]
    return pair // n_row, pair % n_row


def _seed_successor(
    rv: _RowValues, a: np.ndarray, b: np.ndarray, n_col: int
) -> dict[int, int] | None:
    """最大の「同じずれ幅」の成分から、1 時刻の遷移（列 → 次の列）を作る。

    同じずれ幅の行対は同じ遷移を共有するので、行対と遷移の二部グラフの成分がずれ幅に対応する。
    幅 w の系列では、ずれ k の遷移は 1 系列あたり w - k 個なので、最大の成分が 1 時刻になる。
    """
    pair, i, j = rv.transitions(a, b)
    edge = np.concatenate([i.astype(np.int64) * n_col + j, j.astype(np.int64) * n_col + i])
    side = np.concatenate([pair, pair + len(a)])
    uniq, votes = np.unique(edge, return_counts=True)
    kept = uniq[votes >= MIN_SEED_VOTES]
    if len(kept) == 0:
        return None
    use = np.isin(edge, kept)
    n = len(kept)
    size = n + 2 * len(a)
    graph = coo_matrix(
        (np.ones(use.sum()), (np.searchsorted(kept, edge[use]), side[use] + n)), shape=(size, size)
    )
    label = connected_components(graph, directed=False)[1][:n]
    step = kept[label == np.bincount(label).argmax()]
    src, dst = step // n_col, step % n_col
    if len(np.unique(src)) != len(src) or len(np.unique(dst)) != len(dst):
        raise ValueError("1 時刻の遷移が一対一になりません")
    return dict(zip(src.tolist(), dst.tolist(), strict=True))


def _paths(successor: dict[int, int], n_col: int) -> tuple[np.ndarray, np.ndarray]:
    """遷移をたどった (系列番号, 系列内の位置)。属さない列は -1。"""
    series, position = np.full(n_col, -1), np.full(n_col, -1)
    heads = sorted(set(successor) - set(successor.values()))
    for g, head in enumerate(heads):
        node: int | None = head
        p = 0
        while node is not None:
            series[node], position[node] = g, p
            node, p = successor.get(node), p + 1
    return series, position


def _pair_lags(
    rv: _RowValues, a: np.ndarray, b: np.ndarray, series: np.ndarray, position: np.ndarray
) -> np.ndarray:
    """行対のずれ幅（b 側の位置 − a 側の位置）。票の 9 割以上がそろわない行対は 0。"""
    pair, i, j = rv.transitions(a, b)
    same = (series[i] >= 0) & (series[i] == series[j])
    limit = int(position.max())
    votes = np.zeros((len(a), 2 * limit + 1), dtype=np.int64)
    np.add.at(votes, (pair[same], position[j][same] - position[i][same] + limit), 1)
    top = votes.max(axis=1)
    sure = (top >= MIN_EDGE_VOTES) & (top >= 0.9 * votes.sum(axis=1))
    return np.where(sure, votes.argmax(axis=1) - limit, 0)


def _merge_series(
    rv: _RowValues, a: np.ndarray, b: np.ndarray, lag: np.ndarray, n_col: int
) -> np.ndarray:
    """全てのずれ幅の票から列の相対位置を決め、欠けの無い最頻の幅の系列だけを返す。"""
    swap = lag < 0
    a, b, lag = np.where(swap, b, a), np.where(swap, a, b), np.abs(lag)
    pair, i, j = rv.transitions(a, b)
    edges, votes = np.unique(np.stack([i, j, lag[pair]]), axis=1, return_counts=True)
    root, offset = np.arange(n_col), np.zeros(n_col, dtype=np.int64)
    members: dict[int, dict[int, int]] = {c: {0: c} for c in range(n_col)}
    for e in np.argsort(-votes, kind="stable"):
        if votes[e] < MIN_EDGE_VOTES:
            break
        ci, cj, k = (int(v) for v in edges[:, e])
        ri, rj = int(root[ci]), int(root[cj])
        shift = int(offset[ci]) + k - int(offset[cj])
        if ri == rj or any(p + shift in members[ri] for p in members[rj]):
            continue  # 票の少ない側の矛盾は採らない
        for p, c in members.pop(rj).items():
            members[ri][p + shift] = c
            root[c], offset[c] = ri, p + shift
    complete = [
        [m[p] for p in range(min(m), max(m) + 1)]
        for m in members.values()
        if len(m) > 1 and len(m) == max(m) - min(m) + 1
    ]
    if not complete:
        return np.zeros((0, 0), dtype=np.int64)
    lengths = Counter(len(s) for s in complete if len(s) > 4)
    if not lengths:
        return np.zeros((0, 0), dtype=np.int64)
    width = max(lengths, key=lambda w: (lengths[w], w))
    return np.array([s for s in complete if len(s) == width], dtype=np.int64)


def canonical_order(order: np.ndarray) -> np.ndarray:
    """系列を先頭の列番号の順に並べる。左右の向きは、最小の列番号が前半に来る側に固定する。"""
    if order.size == 0:
        return order
    if int(np.argmin(order)) % order.shape[1] >= order.shape[1] / 2:
        order = order[:, ::-1]
    return order[np.argsort(order[:, 0])]


def _mix(x: np.ndarray) -> np.ndarray:
    """uint64 の撹拌（splitmix64）。"""
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def exact_links(x: np.ndarray, order: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """重なる全セル（0 を含む）が一致する行対を (a, b, k) で返す。k = 0 は a < b だけ。

    ハッシュで候補を探し、元の値で一致を確かめる。
    """
    width = order.shape[1] if order.size else 0
    if width == 0 or len(rows) == 0:
        return np.zeros((0, 3), dtype=np.int64)
    v = x[rows][:, order]  # (行, 系列, 時刻)
    salt = np.arange(1, len(order) + 1, dtype=np.uint64)[None, :, None]
    cell = _mix(v.view(np.uint64) + _mix(salt * np.uint64(0x9E3779B97F4A7C15)))
    step_hash = np.where(v != 0, cell, np.uint64(0)).sum(axis=1, dtype=np.uint64)
    step_nonzero = (v != 0).sum(axis=1)
    weight = _mix(np.arange(1, width + 1, dtype=np.uint64)) | np.uint64(1)
    found: list[tuple[int, int, int]] = []
    for k in range(width):
        w = width - k
        enough = step_nonzero[:, :w].sum(axis=1) >= MIN_LINK_NONZERO
        head = (step_hash[:, :w] * weight[:w]).sum(axis=1, dtype=np.uint64)
        tail = (step_hash[:, k:] * weight[:w]).sum(axis=1, dtype=np.uint64)
        by_tail = np.argsort(tail, kind="stable")
        lo = np.searchsorted(tail[by_tail], head, side="left")
        hi = np.searchsorted(tail[by_tail], head, side="right")
        for a in np.flatnonzero(enough & (hi > lo)):
            for b in by_tail[lo[a] : hi[a]]:
                if (a < b if k == 0 else a != b) and np.array_equal(v[a, :, :w], v[b, :, k:]):
                    found.append((int(rows[a]), int(rows[b]), k))
    return np.array(found, dtype=np.int64).reshape(-1, 3)


def recover_structure(x: np.ndarray) -> Structure:
    """特徴量だけから、列の系列と行の鎖を復元する。見つからなければ系列 0 本を返す。"""
    n_row, n_col = x.shape
    rows = np.flatnonzero(on_cent_rows(x))
    order = np.zeros((0, 0), dtype=np.int64)
    if len(rows):
        rv = _RowValues(x[rows])
        a, b = _candidate_pairs(rv, len(rows))
        shared, ratio = rv.overlap(a, b)
        strong = (shared >= MIN_SHARED) & (ratio >= SEED_OVERLAP)
        successor = _seed_successor(rv, a[strong], b[strong], n_col) if strong.any() else None
        if successor:
            series, position = _paths(successor, n_col)
            vote = (shared >= MIN_SHARED) & (ratio >= VOTE_OVERLAP)
            a, b = a[vote], b[vote]
            lag = _pair_lags(rv, a, b, series, position)
            order = _merge_series(rv, a[lag != 0], b[lag != 0], lag[lag != 0], n_col)
    order = canonical_order(order)
    links = exact_links(x, order, rows)
    graph = coo_matrix((np.ones(len(links)), (links[:, 0], links[:, 1])), shape=(n_row, n_row))
    chain = connected_components(graph, directed=False)[1].astype(np.int64)
    return Structure(order=order, links=links, chain=chain)
