"""学習前に確かめるラベル独立性。P3 の CV も同じ関数を通す。

`build`・`fit` を差し替えられるのは、リークのある実装を渡して検査が失敗することを
テストで確かめるため。本番は既定値だけを使う。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
import structure as structure_module
import target_link as target_module
from data import Dataset
from fold_state import FoldState, LocationNotFoundError, fit_state
from structure import Structure, recover_structure

from kumite.checks import perturb_targets
from kumite.crossfit import Split
from kumite.provenance import array_sha256

BuildStructure = Callable[[Dataset], Structure]
# (全行の特徴量, 構造, 全学習行の target, fit に使う行) → 状態
FitState = Callable[[np.ndarray, Structure, np.ndarray, np.ndarray], FoldState]


def build_structure(data: Dataset) -> Structure:
    return recover_structure(data.all_features())


def fit_on_rows(x: np.ndarray, structure: Structure, y: np.ndarray, rows: np.ndarray) -> FoldState:
    return fit_state(x, structure, rows, y[rows])


def structure_hashes(s: Structure) -> dict[str, str]:
    return {name: array_sha256(getattr(s, name)) for name in ("order", "links", "chain")}


def thresholds() -> dict[str, float]:
    """構造と target の位置の復元に使った閾値。"""
    names = {
        structure_module: (
            "MAX_VALUE_CELLS",
            "MIN_SHARED",
            "SEED_OVERLAP",
            "VOTE_OVERLAP",
            "MIN_SEED_VOTES",
            "MIN_EDGE_VOTES",
            "MIN_LINK_NONZERO",
        ),
        target_module: ("MAX_STEPS", "MIN_SUPPORT", "MIN_MATCH"),
    }
    return {name: getattr(module, name) for module, found in names.items() for name in found}


def check_structure_label_free(
    data: Dataset, structure: Structure, build: BuildStructure = build_structure
) -> dict[str, object]:
    """全行の target を書き換えて作り直しても、使う構造と完全に一致することを確かめる。"""
    changed = replace(data, y=perturb_targets(data.y, np.ones(data.n_train, dtype=bool)))
    expected = structure_hashes(structure)
    if structure_hashes(build(changed)) != expected:
        raise ValueError("構造が target に依存しています")
    return {"structure": expected}


def fit_boundaries(splits: Sequence[Split], inners: Sequence[Split]) -> dict[str, np.ndarray]:
    """前処理を fit する境界の名前と行。内側は木の数の決定、外側は再学習に使う。"""
    rows: dict[str, np.ndarray] = {}
    for k, ((train_idx, _), (inner_fit, _)) in enumerate(zip(splits, inners, strict=True)):
        rows[f"fold{k}/inner_fit"] = inner_fit
        rows[f"fold{k}/outer_train"] = train_idx
    return rows


@dataclass(frozen=True)
class CheckedStates:
    """ラベル独立性を確かめた状態。

    hashes は検査した時点で確定した文字列で、後から状態が変わっても追随しない。
    from_changed は、fit の行以外の target を書き換えて作った状態と、その target。特徴行列の
    期待値はこちらから作るので、隠すべき target を読んだ特徴量は実際の入力と一致しない。
    """

    states: dict[str, FoldState]
    hashes: dict[str, str]
    from_changed: dict[str, tuple[FoldState, np.ndarray]]


def check_states_label_independent(
    x: np.ndarray,
    structure: Structure,
    y: np.ndarray,
    boundaries: Mapping[str, np.ndarray],
    fit: FitState = fit_on_rows,
) -> CheckedStates:
    """fit の行以外（内側の stop 行・外側の検証行）の target を全て書き換えても、状態が同じこと。"""
    checked = CheckedStates({}, {}, {})
    for name, rows in boundaries.items():
        hidden = np.ones(len(y), dtype=bool)
        hidden[rows] = False
        state = fit(x, structure, y, rows)
        fingerprint = state.fingerprint()  # 書き換えた target での fit より前に確定する
        y_changed = perturb_targets(y, hidden)
        try:
            changed = fit(x, structure, y_changed, rows)
        except LocationNotFoundError:  # 書き換えたせいで位置が決まらなくなるのも依存にあたる
            changed = None
        if changed is None or changed.fingerprint() != fingerprint:
            raise ValueError(f"{name}: 前処理の状態が fit の行以外の target に依存しています")
        checked.states[name] = state
        checked.hashes[name] = fingerprint
        checked.from_changed[name] = (changed, y_changed)
    return checked


def check_used_states(
    checked_hashes: Mapping[str, str], used: Mapping[str, FoldState]
) -> dict[str, str]:
    """学習で実際に使った状態が、検査した時点の状態と同じことを確かめる。"""
    return check_used_hashes(checked_hashes, {k: s.fingerprint() for k, s in used.items()})


def check_used_hashes(expected: Mapping[str, str], used: Mapping[str, str]) -> dict[str, str]:
    if dict(used) != dict(expected):
        names = sorted(k for k in expected.keys() | used.keys() if expected.get(k) != used.get(k))
        raise ValueError(f"学習に使ったものが、検査した時点と違います: {names}")
    return dict(used)
