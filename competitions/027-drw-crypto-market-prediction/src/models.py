"""モデルの学習と保存。学習ラベルの変換と時間重みも fold の学習行だけで決める。

- model_kind: "lgb"（LightGBM）、"ridge"（標準化した特徴の Ridge）、"mlp"（3 層 MLP、GPU）
- n_subsets > 1: 学習行を等間隔に間引いた n 個の部分集合（rows[i::n]）で別々に学習し、予測を平均する
- MLP の損失: (1 - w) * MSE + w * (1 - バッチ内 Pearson)。w = loss_corr_weight

- ラベルのクリップ（H3）: 学習行の label の分位点で切る。検証 label は元の値のまま採点する
- 時間重み（H2）: 学習行の最後の時刻からの経過日数に対し、半減期で指数的に減らす（平均 1 に正規化）
- 反復回数は固定し、検証 label は early stopping に使わない
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import lightgbm as lgb
import numpy as np
import pandas as pd
from features import FeatureSpec, Preprocessor, fit_preprocessor

from kumite.gbdt import fit_lightgbm_fixed
from kumite.provenance import file_sha256

MODEL_KINDS = ("lgb", "ridge", "mlp")


@dataclass(frozen=True)
class RecipeConfig:
    name: str
    description: str
    changed_one_thing: str
    features: FeatureSpec
    clip_quantile: float | None = None  # 0.005 なら 0.5% 点と 99.5% 点で切る
    half_life_days: float | None = None
    lgb_overrides: dict[str, Any] = field(default_factory=dict[str, Any])
    model_kind: str = "lgb"
    n_subsets: int = 1
    ridge_alpha_rel: float | None = None  # Ridge の alpha = ridge_alpha_rel * 学習行数
    loss_corr_weight: float = 0.0

    def __post_init__(self) -> None:
        if self.model_kind not in MODEL_KINDS:
            raise ValueError(f"model_kind {self.model_kind!r} は {MODEL_KINDS} のいずれか")
        if self.n_subsets < 1 or (self.n_subsets > 1 and self.model_kind != "lgb"):
            raise ValueError("n_subsets > 1 は lgb だけで使う")
        if (self.model_kind == "ridge") != (self.ridge_alpha_rel is not None):
            raise ValueError("ridge_alpha_rel は ridge のときだけ必須")
        if not 0.0 <= self.loss_corr_weight <= 1.0 or (
            self.loss_corr_weight > 0 and self.model_kind != "mlp"
        ):
            raise ValueError("loss_corr_weight は mlp だけで [0, 1]")
        if self.model_kind != "lgb" and not self.features.standardize:
            raise ValueError("ridge と mlp は標準化した特徴を使う")

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "name": self.name,
            "description": self.description,
            "changed_one_thing": self.changed_one_thing,
            "features": self.features.to_dict(),
            "clip_quantile": self.clip_quantile,
            "half_life_days": self.half_life_days,
            "lgb_overrides": dict(sorted(self.lgb_overrides.items())),
        }
        # P6 で足した項目は既定値以外のときだけ出す（P4 の run の計画ハッシュを変えない）
        if self.model_kind != "lgb":
            out["model_kind"] = self.model_kind
        if self.n_subsets != 1:
            out["n_subsets"] = self.n_subsets
        if self.ridge_alpha_rel is not None:
            out["ridge_alpha_rel"] = self.ridge_alpha_rel
        if self.loss_corr_weight:
            out["loss_corr_weight"] = self.loss_corr_weight
        return out


@dataclass(frozen=True)
class CommonConfig:
    seed: int
    lgb_params: dict[str, Any]
    full_refit_rule: str
    mlp_params: dict[str, Any] = field(default_factory=dict[str, Any])

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "seed": self.seed,
            "lgb_params": dict(sorted(self.lgb_params.items())),
            "full_refit_rule": self.full_refit_rule,
        }
        if self.mlp_params:
            out["mlp_params"] = dict(sorted(self.mlp_params.items()))
        return out


@dataclass(frozen=True)
class TrainState:
    """学習行だけから決まる前処理の状態（不変条件で比較する）。"""

    preprocessor: dict[str, object]
    clip_bounds: tuple[float, float] | None
    weights_sha: str | None
    target_sha: str

    def to_dict(self) -> dict[str, object]:
        return {
            "preprocessor": self.preprocessor,
            "clip_bounds": None if self.clip_bounds is None else list(self.clip_bounds),
            "weights_sha": self.weights_sha,
            "target_sha": self.target_sha,
        }


def _sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def training_target(
    y_train: np.ndarray, clip_quantile: float | None
) -> tuple[np.ndarray, tuple[float, float] | None]:
    if clip_quantile is None:
        return y_train.astype(np.float64), None
    if not 0.0 < clip_quantile < 0.5:
        raise ValueError(f"clip_quantile {clip_quantile} は (0, 0.5) の範囲")
    lo, hi = np.quantile(y_train, [clip_quantile, 1.0 - clip_quantile])
    return np.clip(y_train, lo, hi), (float(lo), float(hi))


def recency_weights(time_train: pd.Series, half_life_days: float | None) -> np.ndarray | None:
    if half_life_days is None:
        return None
    if half_life_days <= 0:
        raise ValueError("half_life_days は正の値")
    age_days = (time_train.max() - time_train) / pd.Timedelta(days=1)
    w = np.power(0.5, age_days.to_numpy(dtype=np.float64) / half_life_days)
    return w / w.mean()


def prepare_training(
    x_train: np.ndarray, y_train: np.ndarray, time_train: pd.Series, recipe: RecipeConfig
) -> tuple[Preprocessor, np.ndarray, np.ndarray, np.ndarray | None, TrainState]:
    """学習行だけから前処理・学習ラベル・重みを作る（検証行は渡さない）。"""
    pre = fit_preprocessor(x_train, recipe.features)
    x_fit = pre.transform(x_train)
    y_fit, bounds = training_target(y_train, recipe.clip_quantile)
    weights = recency_weights(time_train, recipe.half_life_days)
    state = TrainState(
        preprocessor=pre.state(),
        clip_bounds=bounds,
        weights_sha=None if weights is None else _sha(weights),
        target_sha=_sha(y_fit),
    )
    return pre, x_fit, y_fit, weights, state


@dataclass
class FittedModel:
    preprocessor: Preprocessor
    booster: lgb.Booster

    def predict(self, x: np.ndarray) -> np.ndarray:
        feats = self.preprocessor.transform(x)
        pred = np.asarray(self.booster.predict(feats), dtype=np.float64)
        return pred

    def save(self, model_path: Path, meta_path: Path) -> None:
        self.booster.save_model(str(model_path))
        meta = {
            "preprocessor": self.preprocessor.state(),
            "feature_names": list(self.preprocessor.names),
            "num_trees": int(self.booster.num_trees()),
            "model_sha256": file_sha256(model_path),
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")

    @staticmethod
    def load(model_path: Path, meta_path: Path) -> FittedModel:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if file_sha256(model_path) != meta["model_sha256"]:
            raise ValueError("model.txt のハッシュがメタデータと一致しません")
        state = meta["preprocessor"]
        pre = Preprocessor(
            keep=np.array(state["keep"], dtype=np.int64),
            duplicated=tuple(state["duplicated"]),
            drifted=tuple(state["drifted"]),
            add_market_features=bool(state["add_market_features"]),
        )
        if list(pre.names) != meta["feature_names"]:
            raise ValueError("特徴量名がメタデータと一致しません")
        booster = lgb.Booster(model_file=str(model_path))
        if booster.num_feature() != len(pre.names):
            raise ValueError("モデルの特徴数が前処理と一致しません")
        return FittedModel(pre, booster)


class Predictor(Protocol):
    preprocessor: Preprocessor

    def predict(self, x: np.ndarray) -> np.ndarray: ...


@dataclass
class SubsetEnsemble:
    """等間隔に間引いた部分集合ごとの LightGBM の平均（19 位解法の着眼点）。"""

    preprocessor: Preprocessor
    boosters: list[lgb.Booster]

    def predict(self, x: np.ndarray) -> np.ndarray:
        feats = self.preprocessor.transform(x)
        preds = [np.asarray(b.predict(feats), dtype=np.float64) for b in self.boosters]
        return np.mean(preds, axis=0)


@dataclass
class RidgeModel:
    preprocessor: Preprocessor
    coef: np.ndarray
    intercept: float

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.preprocessor.transform(x).astype(np.float64) @ self.coef + self.intercept


def fit_ridge(x_fit: np.ndarray, y_fit: np.ndarray, alpha_rel: float) -> tuple[np.ndarray, float]:
    x = x_fit.astype(np.float64)
    mean_x, mean_y = x.mean(0), float(y_fit.mean())
    xc = x - mean_x
    gram = xc.T @ xc
    coef = np.linalg.solve(gram + alpha_rel * len(x) * np.eye(len(gram)), xc.T @ (y_fit - mean_y))
    return coef, mean_y - float(mean_x @ coef)


@dataclass
class MLPModel:
    preprocessor: Preprocessor
    module: Any  # torch.nn.Module（型情報を持たない依存を表に出さない）

    def predict(self, x: np.ndarray) -> np.ndarray:
        import torch

        feats = self.preprocessor.transform(x)
        device = next(self.module.parameters()).device
        self.module.eval()
        out: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(feats), 65536):
                xb = torch.from_numpy(feats[start : start + 65536]).to(device)
                out.append(self.module(xb).squeeze(1).double().cpu().numpy())
        return np.concatenate(out)


PEARSON_LOSS_EPS = 1e-12


def pearson_loss(pred: Any, target: Any) -> Any:
    """1 - バッチ内 Pearson（torch テンソル）。

    平方和を平方根の前に下限で押さえる。定数の予測や target（バッチサイズ 1 を含む）では平方和が 0 になり、
    sqrt(0) の微分が無限大になって逆伝播が NaN になるため（平方根の外に eps を足すだけでは防げない）。
    P04（2026-12-21）は修正前の式（平方根の外に 1e-12）で学習した。
    """
    pc = pred - pred.mean()
    tc = target - target.mean()
    pred_ss = pc.square().sum().clamp_min(PEARSON_LOSS_EPS)
    target_ss = tc.square().sum().clamp_min(PEARSON_LOSS_EPS)
    return 1.0 - (pc * tc).sum() / (pred_ss.sqrt() * target_ss.sqrt())


def fit_mlp(
    x_fit: np.ndarray, y_fit: np.ndarray, params: dict[str, Any], corr_weight: float, seed: int
) -> Any:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from torch import nn

    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hidden = [int(h) for h in params["hidden"]]
    layers: list[nn.Module] = []
    width = x_fit.shape[1]
    for h in hidden:
        layers += [nn.Linear(width, h), nn.SiLU(), nn.Dropout(float(params["dropout"]))]
        width = h
    layers.append(nn.Linear(width, 1))
    module = nn.Sequential(*layers).to(device)
    opt = torch.optim.SGD(
        module.parameters(),
        lr=float(params["lr"]),
        momentum=float(params["momentum"]),
        nesterov=True,
        weight_decay=float(params["weight_decay"]),
    )
    epochs, batch = int(params["epochs"]), int(params["batch_size"])
    steps = epochs * ((len(x_fit) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    xt = torch.from_numpy(x_fit).to(device)
    yt = torch.from_numpy(y_fit.astype(np.float32)).to(device)
    gen = torch.Generator(device=device).manual_seed(seed)
    module.train()
    for _ in range(epochs):
        order = torch.randperm(len(xt), device=device, generator=gen)
        for start in range(0, len(xt), batch):
            idx = order[start : start + batch]
            pred = module(xt[idx]).squeeze(1)
            loss = (1.0 - corr_weight) * nn.functional.mse_loss(pred, yt[idx])
            if corr_weight > 0:
                loss = loss + corr_weight * pearson_loss(pred, yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    if not all(bool(torch.isfinite(p).all()) for p in module.parameters()):
        raise ValueError("MLP の重みに NaN/Inf があります")
    return module


def fit_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    time_train: pd.Series,
    recipe: RecipeConfig,
    common: CommonConfig,
    seed: int,
) -> tuple[Predictor, TrainState]:
    pre, x_fit, y_fit, weights, state = prepare_training(x_train, y_train, time_train, recipe)
    if recipe.model_kind != "lgb" and weights is not None:
        raise ValueError("学習重みは lgb だけで使う")
    if recipe.model_kind == "ridge":
        assert recipe.ridge_alpha_rel is not None
        coef, intercept = fit_ridge(x_fit, y_fit, recipe.ridge_alpha_rel)
        return RidgeModel(pre, coef, intercept), state
    if recipe.model_kind == "mlp":
        module = fit_mlp(x_fit, y_fit, common.mlp_params, recipe.loss_corr_weight, seed)
        return MLPModel(pre, module), state
    params = {**common.lgb_params, **recipe.lgb_overrides, "seed": seed, "early_stopping": None}
    boosters: list[lgb.Booster] = []
    for i in range(recipe.n_subsets):
        rows = np.arange(i, len(x_fit), recipe.n_subsets)
        frame = pd.DataFrame(x_fit[rows], columns=list(pre.names), copy=False)
        w = None if weights is None else weights[rows]
        boosters.append(fit_lightgbm_fixed(frame, y_fit[rows], params, (), sample_weight=w))
    if recipe.n_subsets == 1:
        return FittedModel(pre, boosters[0]), state
    return SubsetEnsemble(pre, boosters), state


def validate_lgb_model(path: Path, settings: Any = None) -> dict[str, str]:
    """`ValidatorContract` 用: LightGBM モデルを読み込めることと、木の数を確かめる。"""
    booster = lgb.Booster(model_file=str(path))
    expected = None if settings is None else settings.get("num_trees")
    if expected is not None and int(booster.num_trees()) != int(expected):
        raise ValueError(f"木の数 {booster.num_trees()} が {expected} と違います")
    return {"model.txt": file_sha256(path)}
