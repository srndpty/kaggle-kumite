"""互いに重ならない 3 組の（学習・内側 holdout・外側検証）。

絵の内容ハッシュを固定 seed で混ぜた値 u（64bit）だけで、行の区画を決める。同じ絵は、クラスや key_id が
違っても同じ u になるので、必ず同じ区画に入る。区画の中では、クラスごとに u の小さい順に決まった数を取る。

- 学習行も組の間で共有しない。3 組のスコアの差には、データと初期値の両方の違いが出る。
  同じ配布物から取り、描いた人の重なりも調べられないので、厳密に独立な標本ではない
- 学習行は u の小さい順に取るので、件数の少ない学習集合は多い学習集合に含まれる
- test と完全に同じ絵は、学習・検証のどちらにも使わない
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

SPLIT_VERSION = "drawing-hash-3rep-s42-v1"
SPLIT_SEED = 42
N_REPEATS = 3
VALID_PER_CLASS = 300
INNER_PER_CLASS = 100
# 区画の幅。残り（1 − 3 × (2% + 1%) = 91%）を 3 等分して学習プールにする
VALID_SHARE = 0.02
INNER_SHARE = 0.01


@dataclass(frozen=True)
class Repeat:
    pool: np.ndarray  # 学習に使える全行。クラスごとに u の小さい順
    inner: np.ndarray  # checkpoint の選択だけに使う行
    valid: np.ndarray  # 採点だけに使う行


def mix(digest: np.ndarray, seed: int = SPLIT_SEED) -> np.ndarray:
    """内容ハッシュを seed で混ぜる（splitmix64 の仕上げ）。全単射なので、同じ絵だけが同じ値になる。"""
    z = digest.astype(np.uint64) + np.uint64((0x9E3779B97F4A7C15 * (seed + 1)) % 2**64)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def zone_edges() -> np.ndarray:
    """区画の境界。順に 検証0・内側0・検証1・内側1・検証2・内側2・学習0・学習1・学習2。"""
    pool = (1 - N_REPEATS * (VALID_SHARE + INNER_SHARE)) / N_REPEATS
    widths = [VALID_SHARE, INNER_SHARE] * N_REPEATS + [pool] * N_REPEATS
    return np.cumsum(widths)[:-1]


def _head_per_class(
    rows: np.ndarray, label: np.ndarray, n_classes: int, count: int, what: str
) -> np.ndarray:
    """rows（クラス順に並んだ行）から、クラスごとに先頭の count 行を取る。"""
    counts = np.bincount(label[rows], minlength=n_classes)
    if (counts < count).any():
        worst = int(counts.argmin())
        raise ValueError(
            f"{what}: クラス {worst} は {counts[worst]} 行しかなく、{count} 行取れません"
        )
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    return rows[(starts[:, None] + np.arange(count)).ravel()]


def build_repeats(
    label: np.ndarray,
    digest: np.ndarray,
    key_id: np.ndarray,
    test_digest: np.ndarray,
    n_classes: int,
    *,
    valid_per_class: int = VALID_PER_CLASS,
    inner_per_class: int = INNER_PER_CLASS,
) -> list[Repeat]:
    u = mix(digest)
    zone = np.searchsorted(zone_edges(), u.astype(np.float64) / 2.0**64, side="right")
    zone[np.isin(digest, test_digest)] = -1
    # クラス → u → key_id の順。key_id は同じ絵が同じクラスに複数あるときの順序を固定するため
    order = np.lexsort((key_id, u, label))
    zone_sorted = zone[order]

    def rows_of(z: int) -> np.ndarray:
        return order[zone_sorted == z]

    return [
        Repeat(
            pool=rows_of(2 * N_REPEATS + k),
            inner=_head_per_class(
                rows_of(2 * k + 1), label, n_classes, inner_per_class, f"内側 {k}"
            ),
            valid=_head_per_class(rows_of(2 * k), label, n_classes, valid_per_class, f"検証 {k}"),
        )
        for k in range(N_REPEATS)
    ]


def training_rows(
    repeat: Repeat,
    label: np.ndarray,
    recognized: np.ndarray,
    n_classes: int,
    per_class: int,
    only_recognized: bool,
) -> np.ndarray:
    """学習プールから、クラスごとに per_class 行を取る。"""
    pool = repeat.pool[recognized[repeat.pool]] if only_recognized else repeat.pool
    return _head_per_class(pool, label, n_classes, per_class, "学習")


def _distinct(values: np.ndarray) -> np.ndarray:
    """重複を除いて昇順にする。1,500 万件の uint64 では np.unique（numpy 2.5）が 10 秒以上かかるため。"""
    ordered = np.sort(values)
    first = np.ones(len(ordered), dtype=bool)
    first[1:] = ordered[1:] != ordered[:-1]
    return ordered[first]


def verify_drawing_groups_disjoint(
    repeats: Sequence[Repeat], digest: np.ndarray, test_digest: np.ndarray
) -> dict[str, object]:
    """どの 2 つの区画（3 組の学習プール・内側・検証と test）にも、同じ絵がないこと。"""
    parts = {"test": _distinct(test_digest)}
    for k, r in enumerate(repeats):
        for name, rows in (("pool", r.pool), ("inner", r.inner), ("valid", r.valid)):
            if len(_distinct(rows)) != len(rows):
                raise ValueError(f"{name}{k} に同じ行が 2 回入っています")
            parts[f"{name}{k}"] = _distinct(digest[rows])
    merged = np.sort(np.concatenate(list(parts.values())))
    shared = _distinct(merged[1:][merged[1:] == merged[:-1]])
    if len(shared):
        where = [name for name, values in parts.items() if np.isin(shared[:1], values).any()]
        raise ValueError(f"同じ絵が複数の区画に入っています（{len(shared)} 種類、例 {where}）")
    return {name: len(values) for name, values in parts.items()}
