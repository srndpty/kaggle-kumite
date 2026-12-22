"""予測器の生成関数（`split.Factory`）。履歴 `History` だけを受け取り、`Fitted` を返す。

- 統計量（median / multi_median / weekday）: 学習しない。状態は記事ごとの統計量
- LightGBM（lgb）: log1p(閲覧数) − log1p(直近 56 日の中央値) を L1 で学習する全記事共通モデル。
  内側の起点（`split.build_inner`）だけで学習例を作り、木の数を決めてから最新の起点で再学習する
- MLP（mlp）: 同じ目的変数・同じ内側の起点・同じ学習セルを使い、記事ごとに 62 日をまとめて出力する（`mlp.py`）
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from data import HORIZON_DAYS
from features import (
    CATEGORICAL,
    MULTI_WINDOWS,
    base_level,
    build_matrix,
    feature_names,
    nanmedian_last,
    page_codes,
    weekday_ratio,
    window_median,
)
from mlp import Block, MlpEnsemble, Net, fit_ensemble, n_page_inputs, page_matrix
from split import Factory, History, Origin, build_inner, verify_inner

from kumite.provenance import array_sha256, file_sha256

PREPARE_WORKERS = 6  # 行列は起点ごとに独立に作る。結果は並列数に依存しない
STAT_KINDS = ("median", "multi_median", "weekday")
MODEL_SUFFIX = {"lgb": "txt", "mlp": "pt"}


@dataclass(frozen=True)
class RecipeConfig:
    name: str
    description: str
    changed_one_thing: str
    model_kind: str
    postprocess: str = "clip"
    parent: str = ""
    blend_with: str = ""  # 指定すると、parent との log1p 空間の平均を生予測にする
    year_ago: bool = True
    loss: str = "l1"  # MLP の損失（mlp.LOSSES）

    @property
    def parents(self) -> tuple[str, ...]:
        return tuple(p for p in (self.parent, self.blend_with) if p)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class CommonConfig:
    seed: int
    fit_rule: str
    sample_rate: float
    lgb_params: dict[str, Any] = field(default_factory=dict)
    mlp_params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


# --- 統計量 ---


@dataclass(frozen=True)
class StatFitted:
    level: np.ndarray  # (n,)
    ratio: np.ndarray  # (n, 7)

    def predict(self, horizon: pd.DatetimeIndex) -> np.ndarray:
        return self.level[:, None] * self.ratio[:, np.asarray(horizon.day_of_week)]

    def fingerprint(self) -> dict[str, str]:
        return {"level": array_sha256(self.level), "ratio": array_sha256(self.ratio)}


def fit_stat(history: History, kind: str) -> StatFitted:
    v = history.values
    level = base_level(v)
    ratio = np.ones((len(v), 7))
    if kind == "multi_median":
        level = np.nan_to_num(
            nanmedian_last(np.column_stack([window_median(v, w) for w in MULTI_WINDOWS])), nan=0.0
        )
    elif kind == "weekday":
        ratio = weekday_ratio(v, history.days[-1])
    elif kind != "median":
        raise ValueError(f"未知の統計量です: {kind!r}")
    return StatFitted(level, ratio)


# --- 学習するモデルの入力 ---


@dataclass(frozen=True)
class TrainInputs:
    """1 つの外側の起点で使う学習入力のすべて。"""

    fit: Block
    stop: Block
    refit: Block
    info: dict[str, object]

    def fingerprint(self) -> dict[str, str]:
        return {
            f"{name}_{part}": array_sha256(getattr(getattr(self, name), part))
            for name in ("fit", "stop", "refit")
            for part in ("x", "y")
        }


def sample_mask(n_pages: int, origin: Origin, rate: float, seed: int) -> np.ndarray:
    """学習例に使う (記事, 予測日)。閲覧数にもレシピにも依存せず、seed と起点の日付だけで決まる。"""
    rng = np.random.default_rng([seed, origin.input_last.toordinal()])
    return rng.random((n_pages, len(origin.valid_days()))) < rate


def origin_block(
    history: History, codes: np.ndarray, origin: Origin, recipe: RecipeConfig, common: CommonConfig
) -> Block:
    """内側の起点 1 つの学習例。特徴量は起点の入力の末尾まで、目的変数は予測窓の観測セルだけ。"""
    end = int((origin.input_last - history.days[0]).days) + 1
    first = int((origin.valid_first - history.days[0]).days)
    horizon = origin.valid_days()
    target = history.values[:, first : first + len(horizon)]
    if target.shape[1] != len(horizon):
        raise ValueError(f"{origin.name}: 目的日付が履歴の外です")
    past = history.values[:, :end]
    keep = sample_mask(len(past), origin, common.sample_rate, common.seed) & ~np.isnan(target)
    y = np.log1p(target) - np.log1p(base_level(past))[:, None]
    if recipe.model_kind == "mlp":
        x = page_matrix(past, origin.input_last, horizon, codes)
        return Block(x, np.where(keep, y, np.nan).astype(np.float32))
    x = build_matrix(past, origin.input_last, horizon, codes, recipe.year_ago, keep)
    return Block(x, y[keep].astype(np.float32))


def _concat(blocks: Sequence[Block]) -> Block:
    return Block(np.concatenate([b.x for b in blocks]), np.concatenate([b.y for b in blocks]))


def prepare_inputs(history: History, recipe: RecipeConfig, common: CommonConfig) -> TrainInputs:
    """外側の履歴だけから、学習・early stopping・再学習の行列を作る。"""
    outer_last = history.days[-1]
    plan = build_inner(outer_last)
    info = verify_inner(plan, outer_last)
    codes = page_codes(history.pages)
    unique = {o.input_last: o for o in (*plan.fit, plan.stop, *plan.refit)}
    with ThreadPoolExecutor(max_workers=PREPARE_WORKERS) as pool:
        built = pool.map(lambda o: origin_block(history, codes, o, recipe, common), unique.values())
        done = dict(zip(unique, built, strict=True))

    def block(o: Origin) -> Block:
        return done[o.input_last]

    if recipe.model_kind == "lgb" and recipe.year_ago:
        col = feature_names(True).index("year_shift")
        info["year_ago_available"] = {
            o.name: round(float(np.mean(~np.isnan(block(o).x[:, col]))), 4)
            for o in (*plan.fit, plan.stop, *plan.refit)
        }
    fit, refit = _concat([block(o) for o in plan.fit]), _concat([block(o) for o in plan.refit])
    parts = {"fit": fit, "stop": block(plan.stop), "refit": refit}
    info["cells"] = {name: int((~np.isnan(b.y)).sum()) for name, b in parts.items()}
    return TrainInputs(fit, block(plan.stop), refit, info)


def predict_matrix(history: History, horizon: pd.DatetimeIndex, recipe: RecipeConfig) -> np.ndarray:
    codes, last = page_codes(history.pages), history.days[-1]
    if recipe.model_kind == "mlp":
        return page_matrix(history.values, last, horizon, codes)
    return build_matrix(history.values, last, horizon, codes, recipe.year_ago)


def from_residual(history: History, residual: np.ndarray) -> np.ndarray:
    """log1p 残差（記事, 予測日）を閲覧数に戻す。"""
    return np.expm1(np.log1p(base_level(history.values))[:, None] + residual)


# --- LightGBM ---


@dataclass(frozen=True)
class GbdtFitted:
    booster: lgb.Booster
    history: History
    recipe: RecipeConfig
    inputs_hash: dict[str, str]
    info: dict[str, object]
    predicted_on: dict[str, str] = field(default_factory=dict)  # predict が実際に使った行列

    def predict(self, horizon: pd.DatetimeIndex) -> np.ndarray:
        x = predict_matrix(self.history, horizon, self.recipe)
        self.predicted_on["predict_x"] = array_sha256(x)
        residual = np.asarray(self.booster.predict(x), dtype=np.float64)
        return from_residual(self.history, residual.reshape(-1, len(horizon)))

    def save(self, path: Path) -> None:
        path.write_text(self.booster.model_to_string(), encoding="utf-8", newline="\n")

    def fingerprint(self) -> dict[str, str]:
        model = np.frombuffer(self.booster.model_to_string().encode("utf-8"), dtype=np.uint8)
        return {**self.inputs_hash, **self.predicted_on, "model": array_sha256(model)}


def _lgb_dataset(block: Block, names: list[str], reference: lgb.Dataset | None) -> lgb.Dataset:
    cats = [c for c in CATEGORICAL if c in names]
    return lgb.Dataset(
        block.x, block.y, feature_name=names, categorical_feature=cats, reference=reference
    )


def fit_gbdt(history: History, recipe: RecipeConfig, common: CommonConfig) -> GbdtFitted:
    """木の数を最も新しい内側の起点で決め、同じ数だけの起点を 64 日新しくして再学習する。"""
    t0 = time.perf_counter()
    inputs = prepare_inputs(history, recipe, common)
    names = list(feature_names(recipe.year_ago))
    params = {"objective": "l1", "metric": "l1", "verbosity": -1, "seed": common.seed}
    params.update(common.lgb_params)
    rounds = int(params.pop("num_boost_round"))
    patience = int(params.pop("early_stopping_rounds"))
    t1 = time.perf_counter()
    train = _lgb_dataset(inputs.fit, names, None)
    searched = lgb.train(
        params,
        train,
        num_boost_round=rounds,
        valid_sets=[_lgb_dataset(inputs.stop, names, train)],
        callbacks=[lgb.early_stopping(patience, verbose=False)],
    )
    best = int(searched.best_iteration)
    stop_l1 = float(searched.best_score["valid_0"]["l1"])
    booster = lgb.train(params, _lgb_dataset(inputs.refit, names, None), num_boost_round=best)
    info: dict[str, object] = {
        **inputs.info,
        "best_iteration": best,
        "hit_round_limit": best >= rounds,
        "stop_l1": stop_l1,
        "gain": dict(zip(names, booster.feature_importance("gain").round(1).tolist(), strict=True)),
        "seconds": {"prepare": round(t1 - t0, 1), "train": round(time.perf_counter() - t1, 1)},
    }
    return GbdtFitted(booster, history, recipe, inputs.fingerprint(), info)


# --- MLP ---


@dataclass(frozen=True)
class MlpFitted:
    ensemble: MlpEnsemble
    history: History
    recipe: RecipeConfig
    inputs_hash: dict[str, str]
    info: dict[str, object]
    predicted_on: dict[str, str] = field(default_factory=dict)  # predict が実際に使った行列

    def predict(self, horizon: pd.DatetimeIndex) -> np.ndarray:
        x = predict_matrix(self.history, horizon, self.recipe)
        self.predicted_on["predict_x"] = array_sha256(x)
        return from_residual(self.history, self.ensemble.predict(x))

    def fingerprint(self) -> dict[str, str]:
        weights = {
            f"model{k}_{name}": array_sha256(value.numpy())
            for k, state in enumerate(self.ensemble.states)
            for name, value in state.items()
        }
        return {**self.inputs_hash, **self.predicted_on, **weights}

    def save(self, path: Path) -> None:
        self.ensemble.save(path)


def fit_mlp(history: History, recipe: RecipeConfig, common: CommonConfig) -> MlpFitted:
    t0 = time.perf_counter()
    inputs = prepare_inputs(history, recipe, common)
    t1 = time.perf_counter()
    ensemble, info = fit_ensemble(
        inputs.fit, inputs.stop, inputs.refit, recipe.loss, common.mlp_params, common.seed
    )
    seconds = {"prepare": round(t1 - t0, 1), "train": round(time.perf_counter() - t1, 1)}
    return MlpFitted(
        ensemble,
        history,
        recipe,
        inputs.fingerprint(),
        {**inputs.info, **info, "seconds": seconds},
    )


def observe_inputs(
    history: History, horizon: pd.DatetimeIndex, recipe: RecipeConfig, common: CommonConfig
) -> dict[str, str]:
    """学習せずに、学習に入るすべての行列と、予測に使う行列のハッシュを取る。

    木の学習は行列と設定だけで決まるので、実データの未来独立性はここまでを比べれば足りる
    （学習まで含む検査は合成データで行う）。
    """
    x = predict_matrix(history, horizon, recipe)
    return {
        **prepare_inputs(history, recipe, common).fingerprint(),
        "predict_x": array_sha256(x),
    }


def checked_keys(kind: str) -> frozenset[str]:
    """未来独立性検査で観測し、実行時にも照合しなければならないハッシュの名前。"""
    if kind in STAT_KINDS:
        return frozenset({"level", "ratio", "prediction"})
    return frozenset(
        {"predict_x", *(f"{n}_{part}" for n in ("fit", "stop", "refit") for part in ("x", "y"))}
    )


def check_used_inputs(
    kind: str,
    origin_name: str,
    observed: Mapping[str, Mapping[str, str]],
    used: Mapping[str, str],
) -> None:
    """検査で観測したハッシュと、実際に使ったもののハッシュが、必須の名前すべてで一致すること。

    観測がない・名前が欠けている場合も、検査できていないので止める。
    """
    if origin_name not in observed:
        raise ValueError(f"{origin_name}: 未来独立性検査の観測がありません")
    expected = observed[origin_name]
    required = checked_keys(kind)
    if frozenset(expected) != required:
        raise ValueError(
            f"{origin_name}: 観測したハッシュの名前が必須の組と違います: "
            f"{sorted(required ^ set(expected))}"
        )
    for name in sorted(required):
        if name not in used:
            raise ValueError(f"{origin_name}: 実行時のハッシュ {name} がありません")
        if used[name] != expected[name]:
            raise ValueError(f"{origin_name}: {name} が検査したものと違います")


def make_factory(recipe: RecipeConfig, common: CommonConfig) -> Factory:
    """レシピから予測器の生成関数を作る。Series は受け取らない。"""
    if recipe.model_kind in STAT_KINDS:
        return lambda history: fit_stat(history, recipe.model_kind)
    if recipe.model_kind == "lgb":
        return lambda history: fit_gbdt(history, recipe, common)
    if recipe.model_kind == "mlp":
        return lambda history: fit_mlp(history, recipe, common)
    raise ValueError(f"未知の model_kind です: {recipe.model_kind!r}")


def dumps(obj: object) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=1)


def model_file_name(kind: str, origin_name: str) -> str:
    return f"{kind}_{origin_name}.{MODEL_SUFFIX[kind]}"


def load_booster(path: Path) -> lgb.Booster:
    return lgb.Booster(model_str=path.read_text(encoding="utf-8"))


def load_fitted(path: Path, history: History, recipe: RecipeConfig) -> GbdtFitted | MlpFitted:
    """保存したモデルから予測器を作り直す。"""
    if recipe.model_kind == "mlp":
        return MlpFitted(MlpEnsemble.load(path), history, recipe, {}, {})
    return GbdtFitted(load_booster(path), history, recipe, {}, {})


def validate_ensemble(ensemble: MlpEnsemble, settings: Mapping[str, Any], label: str) -> None:
    """構造が計画どおりで、全 seed の重みが過不足なくその構造に入り、有限な予測を出すこと。"""
    arch = {
        "n_inputs": n_page_inputs(),
        "n_outputs": HORIZON_DAYS,
        "hidden": settings["hidden"],
        "dropout": settings["dropout"],
    }
    if ensemble.arch != arch:
        raise ValueError(f"{label}: 構造 {ensemble.arch} が計画 {arch} と違います")
    if len(ensemble.states) != settings["n_seeds"]:
        raise ValueError(f"{label}: seed の数が想定と違います")
    for state in ensemble.states:
        try:
            Net(**arch).load_state_dict(state, strict=True)
        except RuntimeError as e:
            raise ValueError(f"{label}: 重みの名前か形が構造と合いません: {e}") from e
        if not all(bool(v.isfinite().all()) for v in state.values()):
            raise ValueError(f"{label}: 重みに NaN/Inf があります")
    probe = ensemble.predict(
        np.stack([np.zeros(arch["n_inputs"]), np.ones(arch["n_inputs"])]).astype(np.float32)
    )
    if probe.shape != (2, HORIZON_DAYS) or not np.isfinite(probe).all():
        raise ValueError(f"{label}: 小さな入力への予測の形か値が不正です")


def validate_model_file(path: Path, settings: Any = None) -> dict[str, str]:
    """`ValidatorContract` 用: モデルを読み込め、特徴量・構造・重み・seed 数が設定と一致すること。"""
    if settings is None:
        raise ValueError("validate_model_file には settings が必要です")
    if settings["kind"] == "mlp":
        validate_ensemble(MlpEnsemble.load(path), settings, path.name)
    else:
        booster = load_booster(path)
        if booster.num_trees() < 1:
            raise ValueError(f"{path.name}: 木がありません")
        if tuple(booster.feature_name()) != feature_names(bool(settings["year_ago"])):
            raise ValueError(f"{path.name}: 特徴量が想定と違います")
    return {path.name: file_sha256(path)}
