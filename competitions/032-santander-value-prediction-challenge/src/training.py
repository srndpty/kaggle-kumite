"""1 fold の学習。内側で木の数を決め、外側の学習行全体で学習し直す。"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from data import Dataset
from features import FeatureSpec, build_features
from fold_state import FoldState
from invariants import CheckedStates, fit_boundaries, fit_on_rows
from postprocess import check_raw_log
from structure import Structure

from kumite.crossfit import Split
from kumite.gbdt import fit_lightgbm_fixed, lightgbm_regression
from kumite.provenance import array_sha256, file_sha256


@dataclass(frozen=True)
class FitInputs:
    """1 つの学習境界で、モデルに渡す行列。"""

    x_fit: np.ndarray
    y_fit: np.ndarray  # log1p(target)
    others: dict[str, np.ndarray]  # 予測だけに使う行の特徴量
    names: list[str]

    def hashes(self) -> dict[str, str]:
        arrays = {"x_fit": self.x_fit, "y_fit": self.y_fit, **self.others}
        return {name: array_sha256(a) for name, a in arrays.items()}


def augmentation_rows(structure: Structure, state: FoldState, y: np.ndarray) -> np.ndarray:
    """学習に足す test 行。fit の行の target の範囲に収まる復元値を持つ行だけを使う。

    fit に使わない学習行（内側の stop・外側の検証）と同じ鎖の test 行があれば止める。
    """
    n = len(y)
    value = state.recovered[n:]
    low, high = y[state.rows].min(), y[state.rows].max()
    extra = n + np.flatnonzero((value >= low) & (value <= high))
    hidden = np.setdiff1d(np.arange(n), state.rows)
    if np.isin(structure.chain[extra], structure.chain[hidden]).any():
        raise ValueError("学習に足す test 行が、隠すべき学習行と同じ鎖にあります")
    return extra


def build_inputs(
    x: np.ndarray,
    structure: Structure,
    y: np.ndarray,
    state: FoldState,
    spec: FeatureSpec,
    others: Mapping[str, np.ndarray],
) -> FitInputs:
    """fit の行は状態が持つ行（と、復元できた test 行）に限る。others は予測だけに使う行番号。"""
    rows, target = state.rows, y[state.rows]
    if spec.augment_test:
        extra = augmentation_rows(structure, state, y)
        rows = np.concatenate([rows, extra])
        target = np.concatenate([target, state.recovered[extra]])
    x_fit, names = build_features(x[rows], structure, state, spec)
    return FitInputs(
        x_fit,
        np.log1p(target),
        {k: build_features(x[rows], structure, state, spec)[0] for k, rows in others.items()},
        names,
    )


def other_rows(
    k: int, splits: Sequence[Split], inners: Sequence[Split], n_all: int
) -> dict[str, dict[str, np.ndarray]]:
    n = sum(len(rows) for rows in splits[k])
    return {
        f"fold{k}/inner_fit": {"stop": inners[k][1]},
        f"fold{k}/outer_train": {"valid": splits[k][1], "test": np.arange(n, n_all)},
    }


def expected_input_hashes(
    x: np.ndarray,
    structure: Structure,
    checked: CheckedStates,
    spec: FeatureSpec,
    splits: Sequence[Split],
    inners: Sequence[Split],
) -> dict[str, str]:
    """隠すべき target を書き換えた状態から作った、特徴行列と学習ラベルのハッシュ。"""
    found: dict[str, str] = {}
    for k in range(len(splits)):
        for name, others in other_rows(k, splits, inners, len(x)).items():
            state, y_changed = checked.from_changed[name]
            inputs = build_inputs(x, structure, y_changed, state, spec, others)
            found |= {f"{name}/{key}": h for key, h in inputs.hashes().items()}
    return found


@dataclass(frozen=True)
class CVOutput:
    oof_raw: np.ndarray
    test_raw: np.ndarray
    oof_recovered: np.ndarray  # 各行を検証した fold の状態で読んだ復元値
    test_recovered: np.ndarray
    models: list[lgb.Booster]
    states: dict[str, FoldState]
    input_hashes: dict[str, str]
    info: list[dict[str, object]]


def train_folds(
    data: Dataset,
    x: np.ndarray,
    structure: Structure,
    splits: Sequence[Split],
    inners: Sequence[Split],
    spec: FeatureSpec,
    params: Mapping[str, Any],
    seed: int,
) -> CVOutput:
    y, n = data.y, data.n_train
    oof_raw, oof_recovered = np.full(n, np.nan), np.full(n, np.nan)
    test_raw = np.zeros(len(data.test_x))
    models: list[lgb.Booster] = []
    states: dict[str, FoldState] = {}
    input_hashes: dict[str, str] = {}
    info: list[dict[str, object]] = []
    boundaries = fit_boundaries(splits, inners)
    early = int(params["early_stopping_rounds"])
    base = {k: v for k, v in params.items() if k != "early_stopping_rounds"}
    for k, (_, valid_idx) in enumerate(splits):
        started = time.perf_counter()
        others = other_rows(k, splits, inners, len(x))
        fold_params = {**base, "seed": seed + k}

        name = f"fold{k}/inner_fit"
        states[name] = fit_on_rows(x, structure, y, boundaries[name])
        inner = build_inputs(x, structure, y, states[name], spec, others[name])
        input_hashes |= {f"{name}/{key}": h for key, h in inner.hashes().items()}
        stop = pd.DataFrame(inner.others["stop"], columns=inner.names)
        rounds = lightgbm_regression(
            pd.DataFrame(inner.x_fit, columns=inner.names),
            inner.y_fit,
            stop,
            np.log1p(y[inners[k][1]]),
            stop.iloc[:0],
            {**fold_params, "early_stopping": early, "metric": "rmse"},
        ).info["best_iteration"]
        del inner, stop

        name = f"fold{k}/outer_train"
        states[name] = fit_on_rows(x, structure, y, boundaries[name])
        outer = build_inputs(x, structure, y, states[name], spec, others[name])
        input_hashes |= {f"{name}/{key}": h for key, h in outer.hashes().items()}
        model = fit_lightgbm_fixed(
            pd.DataFrame(outer.x_fit, columns=outer.names),
            outer.y_fit,
            {**fold_params, "early_stopping": None, "num_boost_round": rounds},
            (),
        )
        oof_raw[valid_idx] = predict(model, outer.others["valid"])
        test_raw += predict(model, outer.others["test"]) / len(splits)
        oof_recovered[valid_idx] = states[name].recovered[valid_idx]
        models.append(model)
        info.append(
            {
                "fold": k,
                "rounds": rounds,
                "n_features": len(outer.names),
                "n_fit_rows": len(outer.y_fit),
                "seconds": round(time.perf_counter() - started, 1),
            }
        )
        print(info[-1], flush=True)
    test_recovered = states["fold0/outer_train"].recovered[n:].copy()
    return CVOutput(
        oof_raw, test_raw, oof_recovered, test_recovered, models, states, input_hashes, info
    )


def predict(model: lgb.Booster, x: np.ndarray) -> np.ndarray:
    """fold ごとの生予測。平均や格納で異常値が隠れる前に、ここで検査する。"""
    raw = np.asarray(model.predict(x), dtype=np.float64)
    check_raw_log(raw, len(x))
    return raw


def model_file_name(k: int) -> str:
    return f"model_fold{k}.txt"


def save_model(model: lgb.Booster, path: Path) -> None:
    path.write_text(model.model_to_string(), encoding="utf-8", newline="\n")


def load_model(path: Path) -> lgb.Booster:
    return lgb.Booster(model_str=path.read_text(encoding="utf-8"))


def validate_model_file(path: Path, settings: Any = None) -> dict[str, str]:
    """読み込めて、木が 1 本以上あり、使う特徴量の種類がレシピと同じことを確かめる。"""
    model = load_model(path)
    groups = sorted({name.split("_", 1)[0] for name in model.feature_name()})
    if model.num_trees() < 1:
        raise ValueError(f"{path.name}: 木がありません")
    if groups != sorted(settings["groups"]):
        raise ValueError(f"{path.name}: 特徴量の種類 {groups} がレシピと違います")
    return {path.name: file_sha256(path)}
