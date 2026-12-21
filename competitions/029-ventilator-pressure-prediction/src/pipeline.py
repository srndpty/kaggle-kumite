"""fold ごとの学習入力の準備と、その経路に沿ったリーク検査（Quality Gate v3 の不変条件）。

学習側の状態（特徴量・標準化・格子・early stopping 用の内側 holdout）は、fold の学習 breath だけで
決める。外側の検証 breath の pressure は採点にだけ使い、early stopping・格子・閾値の選択に使わない。

不変条件:
- `split_breath_group_disjoint`: `split.verify_breath_group_split`
- `feature_label_independence`: pressure を変えても、全 breath の特徴量が 1 ビットも変わらない
- `feature_breath_locality`: ある breath の特徴量は、他の breath の入力を壊しても変わらない
- `train_state_validation_independence`: 学習 breath 以外の入力と pressure を壊しても、
  fold の学習側の状態が変わらない
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from data import STEPS, Breaths
from features import Standardizer, build_features
from postprocess import PressureGrid

from kumite.checks import check_label_independence
from kumite.crossfit import Split

INNER_HOLDOUT_SHARE = 0.1
INNER_SEED = 2029


def _sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def subset(b: Breaths, idx: np.ndarray) -> Breaths:
    return Breaths(
        breath_id=b.breath_id[idx],
        ids=b.ids[idx],
        r=b.r[idx],
        c=b.c[idx],
        time_step=b.time_step[idx],
        u_in=b.u_in[idx],
        u_out=b.u_out[idx],
    )


def inner_holdout(tr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """学習 breath の中から early stopping 用の内側 holdout を切る（外側検証は使わない）。"""
    rng = np.random.default_rng(INNER_SEED)
    pick = rng.permutation(len(tr))[: round(len(tr) * INNER_HOLDOUT_SHARE)]
    held = np.zeros(len(tr), dtype=bool)
    held[pick] = True
    return tr[~held], tr[held]


@dataclass(frozen=True)
class FoldInputs:
    fit_idx: np.ndarray  # 学習に使う breath（内側 holdout を除く）
    stop_idx: np.ndarray  # early stopping 用の内側 holdout
    x_fit: np.ndarray
    y_fit: np.ndarray
    x_stop: np.ndarray
    y_stop: np.ndarray
    standardizer: Standardizer
    grid: PressureGrid

    def state(self) -> dict[str, object]:
        """学習側の状態の指紋。リーク検査で比べる。"""
        return {
            "fit_idx": _sha(self.fit_idx),
            "stop_idx": _sha(self.stop_idx),
            "x_fit": _sha(self.x_fit),
            "y_fit": _sha(self.y_fit),
            "x_stop": _sha(self.x_stop),
            "y_stop": _sha(self.y_stop),
            "standardizer": self.standardizer.fingerprint(),
            "grid": self.grid.to_dict(),
        }


def prepare_fold(
    b: Breaths, pressure: np.ndarray, tr: np.ndarray, rc_onehot: bool = False
) -> FoldInputs:
    """fold の学習 breath だけから学習入力と状態を作る。"""
    fit_idx, stop_idx = inner_holdout(tr)
    x_tr = build_features(subset(b, fit_idx), rc_onehot)
    x_st = build_features(subset(b, stop_idx), rc_onehot)
    return FoldInputs(
        fit_idx=fit_idx,
        stop_idx=stop_idx,
        x_fit=x_tr,
        y_fit=pressure[fit_idx],
        x_stop=x_st,
        y_stop=pressure[stop_idx],
        standardizer=Standardizer.fit(x_tr),
        grid=PressureGrid.fit(pressure[tr]),
    )


def _perturbed_pressure(pressure: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """rows の pressure を、格子の間隔の 300 倍だけ上にずらす。

    格子に乗ったままずらすので、格子の fit に漏れたときは「範囲が変わる」形で検出でき、
    「格子に乗らない」という別の理由では落ちない。
    """
    step = float(np.median(np.diff(np.unique(pressure))))
    out = pressure.copy()
    out[rows] = out[rows] + 300 * step
    return out


INPUT_FIELDS = ("u_in", "time_step", "r", "c", "u_out")
# 置換（巡回）にしない。巡回置換だと、R×C が均等な集合では全体の平均などの集約統計が変わらず、
# 集約統計への依存を見逃す（test_comp029 の異常対照で確認した）。
_R_OTHER = {5: 50, 20: 50, 50: 5}
_C_OTHER = {10: 50, 20: 50, 50: 10}


def perturb_field(b: Breaths, rows: np.ndarray, field: str, seed: int = 0) -> Breaths:
    """rows の breath の入力 field だけを、正常な breath の構造を保ったまま別の値に変える。

    - u_in: [0, 100] の一様乱数
    - time_step: 1.5 倍（狭義単調増加を保つ）
    - r / c: 有効なカテゴリ（R 5/20/50、C 10/20/50）の別の値。置換にならない写像にする
    - u_out: 吸気から呼気への切り替え位置を 25 か 32 に動かす（0 が続いた後に 1 が続く形を保つ）
    """
    rng = np.random.default_rng(seed)
    if field == "u_in":
        u_in = b.u_in.copy()
        u_in[rows] = rng.uniform(0.0, 100.0, size=u_in[rows].shape)
        return replace(b, u_in=u_in)
    if field == "time_step":
        time_step = b.time_step.copy()
        time_step[rows] = time_step[rows] * 1.5
        return replace(b, time_step=time_step)
    if field == "r":
        r = b.r.copy()
        r[rows] = [_R_OTHER[int(v)] for v in r[rows]]
        return replace(b, r=r)
    if field == "c":
        c = b.c.copy()
        c[rows] = [_C_OTHER[int(v)] for v in c[rows]]
        return replace(b, c=c)
    if field == "u_out":
        u_out = b.u_out.copy()
        switch = (u_out[rows] == 0).sum(1)
        moved = np.where(switch >= 29, 25, 32)  # 25〜32 の中で必ず別の位置。巡回シフトにしない
        u_out[rows] = (np.arange(STEPS)[None, :] >= moved[:, None]).astype(u_out.dtype)
        return replace(b, u_out=u_out)
    raise ValueError(f"未知の入力: {field}")


def perturb_all_fields(b: Breaths, rows: np.ndarray) -> Breaths:
    for field in INPUT_FIELDS:
        b = perturb_field(b, rows, field)
    return b


def fold_feature_outputs(
    b: Breaths, pressure: np.ndarray, splits: Sequence[Split], rc_onehot: bool = False
) -> list[np.ndarray]:
    """学習経路（prepare_fold）が作る特徴行列と、検証・推論に使う全 breath の特徴行列。"""
    outputs: list[np.ndarray] = [build_features(b, rc_onehot)]
    for tr, _ in splits:
        inputs = prepare_fold(b, pressure, tr, rc_onehot)
        outputs += [inputs.x_fit, inputs.x_stop]
    return outputs


def check_feature_label_independent(
    b: Breaths,
    pressure: np.ndarray,
    splits: Sequence[Split],
    test: Breaths | None = None,
    rc_onehot: bool = False,
) -> dict[str, object]:
    """全 breath の pressure を壊しても、学習経路の特徴行列（各 fold の fit・内側 holdout）と
    検証・test の特徴行列が 1 ビットも変わらないこと。"""
    every = np.arange(len(b.breath_id))

    def build(y: np.ndarray) -> list[np.ndarray]:
        outputs = fold_feature_outputs(b, y, splits, rc_onehot)
        return outputs if test is None else [*outputs, build_features(test, rc_onehot)]

    check_label_independence(build, pressure, _perturbed_pressure(pressure, every), atol=0.0)
    return {"checked_breaths": len(every), "checked_folds": len(splits), "rc_onehot": rc_onehot}


def locality_sample(n: int, sample: int) -> np.ndarray:
    """局所性の検査に使う breath の位置。先頭・中間・末尾を含み、等間隔で連続しない（重複なし）。"""
    return np.unique(np.linspace(0, n - 1, min(sample, n)).round().astype(np.int64))


def check_feature_breath_locality(
    b: Breaths, sample: int = 200, rc_onehot: bool = False
) -> dict[str, object]:
    """各 breath の特徴量が、その breath の入力だけで決まること。2 通りで確かめる。

    1. 摂動: 先頭・中間・末尾に散らばる sample 個の breath について、それ以外の全 breath（前後どちらも）
       の入力を 1 項目ずつ壊しても（5 項目それぞれと、全項目を同時に）特徴量が変わらない。
    2. 単離: 同じ breath を 1 つだけ取り出して作った特徴量と、逆順に並べた部分集合で作った特徴量が、
       全体で作った特徴量と一致する。前後の breath・breath 方向の累積・並び順への依存は 1 では値が
       変わらないことがある（先頭だけ保持すると直前の breath への依存は見えない）ので、2 で塞ぐ。
    """
    n = len(b.breath_id)
    keep = locality_sample(n, sample)
    others = np.setdiff1d(np.arange(n), keep)
    full = build_features(b, rc_onehot)
    base = full[keep]
    variants = {f: perturb_field(b, others, f) for f in INPUT_FIELDS}
    variants["all"] = perturb_all_fields(b, others)
    for name, bad_b in variants.items():
        if not np.array_equal(base, build_features(bad_b, rc_onehot)[keep]):
            raise ValueError(
                f"ある breath の特徴量が、他の breath の入力（{name}）に依存しています"
            )
    for i in keep:
        if not np.array_equal(full[i], build_features(subset(b, np.array([i])), rc_onehot)[0]):
            raise ValueError(
                f"breath 位置 {int(i)} の特徴量が、単独で作ると変わります（他の breath に依存しています）"
            )
    reversed_keep = keep[::-1]
    if not np.array_equal(base, build_features(subset(b, reversed_keep), rc_onehot)[::-1]):
        raise ValueError("特徴量が breath の並び順に依存しています（他の breath に依存しています）")
    return {
        "checked_breaths": len(keep),
        "checked_positions_first_last": [int(keep[0]), int(keep[-1])],
        "perturbed_breaths": len(others),
        "fields": [*INPUT_FIELDS, "all"],
        "isolation": ["singleton", "reversed_subset"],
    }


def check_train_state_validation_independent(
    b: Breaths, pressure: np.ndarray, splits: Sequence[Split], rc_onehot: bool = False
) -> dict[str, object]:
    """fold ごとに、学習 breath 以外の入力（5 項目を 1 つずつ、および全項目）と pressure を壊しても、
    学習側の状態が変わらないこと。"""
    states: list[dict[str, object]] = []
    for k, (tr, va) in enumerate(splits):
        outside = np.setdiff1d(np.arange(len(b.breath_id)), tr)
        if not np.isin(va, outside).all():
            raise ValueError(f"fold {k}: 検証 breath が学習 breath に含まれています")
        base = prepare_fold(b, pressure, tr, rc_onehot).state()
        bad_p = _perturbed_pressure(pressure, outside)
        variants = {f: perturb_field(b, outside, f) for f in INPUT_FIELDS}
        variants["all"] = perturb_all_fields(b, outside)
        for name, bad_b in variants.items():
            if prepare_fold(bad_b, bad_p, tr, rc_onehot).state() != base:
                raise ValueError(
                    f"fold {k}: 学習 breath 以外（{name} と pressure）を変えると学習側の状態が変わります"
                )
        states.append({"fold": k, "perturbed_breaths": len(outside), **base})
    return {"checked_folds": len(splits), "fields": [*INPUT_FIELDS, "all"], "states": states}
