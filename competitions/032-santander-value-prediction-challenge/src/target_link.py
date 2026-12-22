"""target が、復元した系列のどの位置にあたるかを学習行の target から決め、別の行から値を読む。

target を使うのは `fit_target_location` だけで、渡した行の target しか読まない。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from structure import Structure

MAX_STEPS = 5  # 窓の外側へ何時刻先まで調べるか
MIN_SUPPORT = 30
MIN_MATCH = 0.9


@dataclass(frozen=True)
class TargetLocation:
    """target は、その行の窓を延長したときの系列 `series` の位置 `position` の値にあたる。

    position が width 以上なら order の右側、負なら左側が未来。
    """

    series: int
    position: int
    support: int  # 照合できた行対の数。同じ鎖の行対は独立でないので、下の 2 つも残す
    rows: int  # 照合できた、target を持つ行の数
    chains: int  # その行が属する鎖の数
    match: float  # そのうち target と一致した割合


def _partners(structure: Structure) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(行, 相手, 相手の座標での位置のずれ)。行の位置 p の値は、相手の位置 p + ずれ にある。"""
    a, b, k = structure.links.T
    return np.concatenate([a, b]), np.concatenate([b, a]), np.concatenate([k, -k])


def fit_target_location(
    x: np.ndarray, structure: Structure, rows: np.ndarray, y_rows: np.ndarray
) -> TargetLocation | None:
    """行番号 rows とその target だけから位置を決める。基準に届かなければ None。"""
    target = np.full(len(x), np.nan)
    target[rows] = y_rows
    row, partner, shift = _partners(structure)
    best: TargetLocation | None = None
    for position in [
        *range(structure.width, structure.width + MAX_STEPS),
        *range(-MAX_STEPS, 0),
    ]:
        at = position + shift
        use = (at >= 0) & (at < structure.width) & ~np.isnan(target[row])
        support = int(use.sum())
        if support < MIN_SUPPORT:
            continue
        values = x[partner[use][:, None], structure.order[:, at[use]].T]  # (行対, 系列)
        rate = (np.abs(values - target[row[use]][:, None]) <= 0.01).mean(axis=0)
        series = int(rate.argmax())
        if best is None or rate[series] > best.match:
            used = np.unique(row[use])
            chains = len(np.unique(structure.chain[used]))
            best = TargetLocation(series, position, support, len(used), chains, float(rate[series]))
    return best if best is not None and best.match >= MIN_MATCH else None


def check_locations_agree(locations: Mapping[int, TargetLocation], n_folds: int) -> dict[str, int]:
    """fold 0〜n_folds-1 の全てがそろい、(系列, 位置) が同じことを確かめる。

    欠けた fold や違う位置があれば、多数決などで補わずに止める。
    """
    if set(locations) != set(range(n_folds)):
        raise ValueError(f"fold の結果がそろっていません: {sorted(locations)}")
    found = {(loc.series, loc.position) for loc in locations.values()}
    if len(found) != 1:
        raise ValueError(f"fold によって target の位置が違います: {sorted(found)}")
    series, position = found.pop()
    return {"series": series, "position": position, "n_folds": len(locations)}


def recover_targets(
    x: np.ndarray, structure: Structure, location: TargetLocation | None
) -> np.ndarray:
    """各行の target にあたる値を別の行の特徴量から読む。読めない行は NaN。

    target は正なので、0 は「読めない」とする。相手によって値が食い違う行も NaN にする。
    """
    n = len(x)
    if location is None:
        return np.full(n, np.nan)
    row, partner, shift = _partners(structure)
    at = location.position + shift
    use = (at >= 0) & (at < structure.width)
    value = x[partner[use], structure.order[location.series, at[use]]]
    low, high = np.full(n, np.inf), np.full(n, -np.inf)
    np.minimum.at(low, row[use], value)
    np.maximum.at(high, row[use], value)
    return np.where((low > 0) & (low == high), low, np.nan)
