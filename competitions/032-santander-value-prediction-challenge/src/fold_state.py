"""学習境界（内側の学習行・外側の学習行）ごとに fit する前処理の状態。

内側（木の数の決定）と外側（再学習）で、それぞれの学習行だけから fit し直す。
target から決まるのは `location` と、それで読む `recovered` だけ。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np
from structure import Structure
from target_link import TargetLocation, fit_target_location, recover_targets

from kumite.provenance import array_sha256


class LocationNotFoundError(ValueError):
    """渡された行の target では、target の位置を決められない。"""


@dataclass(frozen=True)
class FoldState:
    rows: np.ndarray  # fit に使った行番号
    columns: np.ndarray  # rows の中で定数でも重複でもない列番号
    location: TargetLocation
    recovered: np.ndarray  # 全行（train、test の順）の復元値。読めない行は NaN

    def __post_init__(self) -> None:
        """渡された配列を後から変えられても影響を受けないよう、コピーして読み取り専用にする。"""
        for name in ("rows", "columns", "recovered"):
            own = np.array(getattr(self, name), copy=True)
            own.setflags(write=False)
            object.__setattr__(self, name, own)

    def snapshot(self) -> dict[str, object]:
        return {
            "rows_sha256": array_sha256(self.rows),
            "columns_sha256": array_sha256(self.columns),
            "n_columns": len(self.columns),
            "location": asdict(self.location),
            "recovered_mask_sha256": array_sha256(~np.isnan(self.recovered)),
            "recovered_values_sha256": array_sha256(self.recovered),
        }

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(self.snapshot(), sort_keys=True).encode()).hexdigest()


def informative_columns(x_rows: np.ndarray) -> np.ndarray:
    """定数の列と、前にある列と全く同じ列を除いた列番号。"""
    seen: set[bytes] = set()
    kept: list[int] = []
    for c in np.flatnonzero((x_rows != x_rows[0]).any(axis=0)):
        key = hashlib.sha256(np.ascontiguousarray(x_rows[:, c]).tobytes()).digest()
        if key not in seen:
            seen.add(key)
            kept.append(int(c))
    return np.array(kept, dtype=np.int64)


def fit_state(
    x: np.ndarray, structure: Structure, rows: np.ndarray, y_rows: np.ndarray
) -> FoldState:
    """rows の特徴量と、その行の target（y_rows）だけから fit する。"""
    location = fit_target_location(x, structure, rows, y_rows)
    if location is None:
        raise LocationNotFoundError(
            "target の位置を決められません。事前計画のとおり run を止めます"
        )
    return FoldState(
        rows, informative_columns(x[rows]), location, recover_targets(x, structure, location)
    )
