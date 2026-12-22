"""特徴行列。どの行の特徴量も、その行の値と、学習行で fit した状態だけから決まる（行をまたがない）。

列名の先頭が種類を表す: `col_`（元の列）、`row_`（行統計量）、`time_`（時間順の特徴）、
`series_`（系列ごとの集約）。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from fold_state import FoldState
from structure import Structure

QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)
WINDOWS = (1, 2, 3, 6, 12, 20)
TARGET_WINDOWS = (3, 6, 12, 40)
RECENT = 14  # 系列ごとの集約で、全期間とは別に見る直近の時刻数
_CHUNK = 4000


@dataclass(frozen=True)
class FeatureSpec:
    """学習に使う特徴量と学習行。最後の 2 つは P6 で足した。"""

    raw_columns: bool
    row_stats: bool
    time_features: bool
    series_stats: bool = False
    augment_test: bool = False  # target を復元できた test 行を学習に足す

    def groups(self) -> tuple[str, ...]:
        flags = {
            "col": self.raw_columns,
            "row": self.row_stats,
            "time": self.time_features,
            "series": self.series_stats,
        }
        return tuple(name for name, used in flags.items() if used)


def row_statistics(x: np.ndarray) -> dict[str, np.ndarray]:
    """列の順序に依らない、非ゼロ値の統計量。非ゼロ値の無い行は NaN（個数は 0）。"""
    n = len(x)
    row, col = np.nonzero(x)
    value = np.log1p(x[row, col])
    by_value = np.lexsort((value, row))
    row, value = row[by_value], value[by_value]
    count = np.bincount(row, minlength=n)
    start = np.concatenate([[0], np.cumsum(count)[:-1]])
    some = count > 0
    safe = np.maximum(count, 1)
    mean = np.bincount(row, weights=value, minlength=n) / safe
    square = np.bincount(row, weights=(value - mean[row]) ** 2, minlength=n) / safe
    is_new = np.ones(len(row), dtype=bool)
    is_new[1:] = (row[1:] != row[:-1]) | (value[1:] != value[:-1])

    def quantile(q: float) -> np.ndarray:
        out = np.full(n, np.nan)
        at = q * (count[some] - 1)
        low = np.floor(at).astype(np.int64)
        high = np.minimum(low + 1, count[some] - 1)
        a, b = value[start[some] + low], value[start[some] + high]
        out[some] = a + (b - a) * (at - low)
        return out

    return {
        "row_nonzero": count.astype(np.float64),
        "row_kinds": np.bincount(row[is_new], minlength=n).astype(np.float64),
        "row_mean": np.where(some, mean, np.nan),
        "row_std": np.where(some, np.sqrt(square), np.nan),
        "row_min": quantile(0.0),
        "row_max": quantile(1.0),
        **{f"row_q{int(q * 100)}": quantile(q) for q in QUANTILES},
    }


def recent_first(structure: Structure, state: FoldState) -> np.ndarray:
    """(系列, 時刻) → 列番号。時刻 0 が、target に最も近い（最も新しい）時刻。"""
    return structure.order if state.location.position < 0 else structure.order[:, ::-1]


def _window(log_v: np.ndarray, nonzero: np.ndarray, name: str) -> dict[str, np.ndarray]:
    """(行, セル) の窓について、非ゼロの割合と、非ゼロ値の対数の平均・最大。"""
    count = nonzero.sum(axis=1)
    some = count > 0
    total = log_v.sum(axis=1)
    return {
        f"time_{name}_rate": nonzero.mean(axis=1),
        f"time_{name}_mean": np.where(some, total / np.maximum(count, 1), np.nan),
        f"time_{name}_max": np.where(some, log_v.max(axis=1), np.nan),
    }


def _first_nonzero(nonzero: np.ndarray) -> np.ndarray:
    """最後の軸で最初に非ゼロになる位置。無ければ軸の長さ。"""
    return np.where(nonzero.any(axis=-1), nonzero.argmax(axis=-1), nonzero.shape[-1])


def time_statistics(x: np.ndarray, columns: np.ndarray, series: int) -> dict[str, np.ndarray]:
    """新しい順に並べた系列の特徴。series は target の系列。"""
    n, (n_series, width) = len(x), columns.shape
    log_v = np.log1p(x[:, columns])  # (行, 系列, 時刻)
    nonzero = log_v > 0
    out: dict[str, np.ndarray] = {}
    target, target_nonzero = log_v[:, series], nonzero[:, series]
    last = _first_nonzero(target_nonzero)
    out["time_target_distance"] = last.astype(np.float64)
    out["time_target_last"] = np.where(
        last < width, target[np.arange(n), np.minimum(last, width - 1)], np.nan
    )
    for w in TARGET_WINDOWS:
        out |= _window(target[:, :w], target_nonzero[:, :w], f"target_w{w}")
    for w in WINDOWS:
        cells = n_series * w
        out |= _window(
            log_v[:, :, :w].reshape(n, cells), nonzero[:, :, :w].reshape(n, cells), f"all_w{w}"
        )
    distance = _first_nonzero(nonzero)
    out["time_all_distance_mean"] = distance.mean(axis=1)
    out["time_all_distance_min"] = distance.min(axis=1).astype(np.float64)
    return out


def series_statistics(x: np.ndarray, columns: np.ndarray) -> dict[str, np.ndarray]:
    """新しい順に並べた系列ごとの、非ゼロ値の対数の集約（上位解法の着眼点。P6）。"""
    log_v = np.log1p(x[:, columns])
    nonzero = log_v > 0
    first = _first_nonzero(nonzero)
    width = columns.shape[1]
    latest = np.take_along_axis(log_v, np.minimum(first, width - 1)[:, :, None], axis=2)[:, :, 0]
    found: dict[str, np.ndarray] = {"latest": np.where(first < width, latest, np.nan)}
    for w in (RECENT, width):
        count = nonzero[:, :, :w].sum(axis=2)
        total = log_v[:, :, :w].sum(axis=2)
        found[f"count{w}"] = count.astype(np.float64)
        found[f"mean{w}"] = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    found["max"] = np.where(first < width, log_v.max(axis=2), np.nan)
    return {
        f"series_{name}_{g}": value[:, g]
        for name, value in found.items()
        for g in range(len(columns))
    }


def build_features(
    x: np.ndarray, structure: Structure, state: FoldState, spec: FeatureSpec
) -> tuple[np.ndarray, list[str]]:
    """x は特徴量を作る行だけを渡す。"""
    parts: list[np.ndarray] = []
    names: list[str] = []
    if spec.raw_columns:
        parts.append(x[:, state.columns])
        names += [f"col_{c}" for c in state.columns]
    if spec.row_stats:
        stats = row_statistics(x[:, state.columns])
        parts.append(np.column_stack(list(stats.values())))
        names += list(stats)
    makers: list[Callable[[np.ndarray], dict[str, np.ndarray]]] = []
    columns = recent_first(structure, state)
    if spec.time_features:
        makers.append(lambda v: time_statistics(v, columns, state.location.series))
    if spec.series_stats:
        makers.append(lambda v: series_statistics(v, columns))
    for make in makers:
        chunks = [make(x[s : s + _CHUNK]) for s in range(0, len(x), _CHUNK)]
        parts.append(np.vstack([np.column_stack(list(c.values())) for c in chunks]))
        names += list(chunks[0])
    if not parts:
        raise ValueError("特徴量が 1 つも選ばれていません")
    return np.hstack(parts), names
