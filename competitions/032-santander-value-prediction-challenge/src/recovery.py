"""正規の復元値。検査した前処理の状態だけから作り、保存・選定・後処理・export の値と照合する。

「復元できない行」の集合は選定そのものを決める。候補どうしで一致していても、全候補が同じように
間違っていれば気付けないので、P2 で確定したハッシュにも固定する。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from fold_state import FoldState

from kumite.crossfit import Split
from kumite.provenance import array_sha256


@dataclass(frozen=True)
class RecoveryPins:
    selection_mask_sha256: str  # 学習行のうち、その行を検証する fold で復元できた行
    test_mask_sha256: str
    test_values_sha256: str


# P2 で確定した値（analysis/p2-audit-r2.json の selection_rows と test_recovery）
P2_PINS = RecoveryPins(
    selection_mask_sha256="ecaaf4ed12f53411c48acf54812b849c0fb839260d07d983a6b0d4a3d934900f",
    test_mask_sha256="a8d2558a5aa43d790f2b315f08030c125852920f6d965a69fba22c29025b53a6",
    test_values_sha256="5393d481c548770e0d78ddcde647c8091e754aa311698e5739c743d2e3232f42",
)


@dataclass(frozen=True)
class Recovery:
    oof: np.ndarray  # 各学習行を、その行を検証する fold の状態で読んだ値。読めない行は NaN
    test: np.ndarray

    def __post_init__(self) -> None:
        for name in ("oof", "test"):
            own = np.array(getattr(self, name), copy=True)
            own.setflags(write=False)
            object.__setattr__(self, name, own)

    @property
    def known(self) -> np.ndarray:
        return ~np.isnan(self.oof)

    def pins(self) -> RecoveryPins:
        return RecoveryPins(
            array_sha256(self.known), array_sha256(~np.isnan(self.test)), array_sha256(self.test)
        )


def canonical_recovery(
    states: Mapping[str, FoldState], splits: Sequence[Split], n_train: int
) -> Recovery:
    """外側の状態から作り直す。test の値が fold によって違えば止める。"""
    outer = [states[f"fold{k}/outer_train"] for k in range(len(splits))]
    oof = np.full(n_train, np.nan)
    for (_, valid_idx), state in zip(splits, outer, strict=True):
        oof[valid_idx] = state.recovered[valid_idx]
    test = outer[0].recovered[n_train:]
    for state in outer[1:]:
        check_same(test, state.recovered[n_train:], "fold ごとの test")
    return Recovery(oof, test)


def check_pins(recovery: Recovery, pins: RecoveryPins) -> None:
    if recovery.pins() != pins:
        raise ValueError("復元値が、P2 で確定したものと違います")


def check_same(expected: np.ndarray, actual: np.ndarray, name: str) -> None:
    if not np.array_equal(expected, actual, equal_nan=True):
        raise ValueError(f"{name}の復元値が、検査した状態から作った値と違います")


def check_recovery(expected: Recovery, oof: np.ndarray, test: np.ndarray) -> dict[str, str]:
    """保存する・保存してある復元値が、正規の値と完全に一致することを確かめる。"""
    check_same(expected.oof, oof, "OOF ")
    check_same(expected.test, test, "test ")
    return {"oof_recovered": array_sha256(oof), "test_recovered": array_sha256(test)}
