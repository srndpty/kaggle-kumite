"""#029 のモデル（行単位 LightGBM と breath 単位の系列モデル）。

どのモデルも `pipeline.prepare_fold` が作る学習入力（fit breath と内側 holdout）だけを受け取る。
反復回数（LightGBM の木の数、系列モデルのエポック）は、内側 holdout の採点対象時刻の MAE で選ぶ
（学習損失が L1 か L2 か、全時刻か吸気だけかによらず共通の基準）。外側の検証 breath は見ない。
fold のモデルは内側 holdout を除いた 90% の breath で学習したものをそのまま使い、全量で学習し直さない。
"""

from __future__ import annotations

import io
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import torch
from data import STEPS
from features import Standardizer, feature_names
from torch import nn

from kumite.provenance import file_sha256


@dataclass(frozen=True)
class RecipeConfig:
    name: str
    description: str
    changed_one_thing: str
    model_kind: str  # "lgb" / "rnn" / "snap"
    train_rows: str = "all"  # "all"（全時刻）/ "insp"（u_out == 0 の時刻だけ）
    loss: str = "l1"  # "l1" / "l2"
    postprocess: str = "none"  # "none" / "snap" / "pmatch_snap"
    parent_rule: str = ""  # snap のとき、親 run を選ぶ規則（例 "best_pooled:E00,E01"）
    rc_onehot: bool = False  # R・C を one-hot の 6 列で入れる（P6）
    mixup_prob: float = 0.0  # 系列モデル: 各標本をこの確率で別の標本と半分ずつ混ぜる（P6）
    aux_diff: int = 0  # 系列モデル: pressure の 1〜aux_diff 時刻の差分も同時に予測する（P6）
    lgb_overrides: dict[str, Any] = field(default_factory=dict)
    rnn_overrides: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.model_kind not in ("lgb", "rnn", "snap"):
            raise ValueError(f"{self.name}: 未知の model_kind {self.model_kind}")
        if self.train_rows not in ("all", "insp") or self.loss not in ("l1", "l2"):
            raise ValueError(f"{self.name}: train_rows / loss が不正です")
        if self.postprocess not in ("none", "snap", "pmatch_snap"):
            raise ValueError(f"{self.name}: 未知の postprocess {self.postprocess}")
        if (self.model_kind == "snap") != bool(self.parent_rule):
            raise ValueError(f"{self.name}: parent_rule は snap のときだけ必要です")
        if self.model_kind != "rnn" and (self.mixup_prob or self.aux_diff):
            raise ValueError(f"{self.name}: mixup_prob / aux_diff は系列モデルだけの設定です")
        if not 0.0 <= self.mixup_prob <= 1.0 or self.aux_diff < 0:
            raise ValueError(f"{self.name}: mixup_prob / aux_diff が範囲外です")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class CommonConfig:
    seed: int
    fit_rule: str
    lgb_params: dict[str, Any]
    rnn_params: dict[str, Any]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def row_mask(u_out: np.ndarray, train_rows: str) -> np.ndarray:
    return np.ones_like(u_out, dtype=bool) if train_rows == "all" else u_out == 0


# --- LightGBM（行単位） ---


def _flat(x: np.ndarray) -> np.ndarray:
    return x.reshape(-1, x.shape[-1])


@dataclass
class LgbFold:
    booster: lgb.Booster
    best_iteration: int
    stop_mae: float

    def predict(self, x: np.ndarray) -> np.ndarray:
        n = x.shape[0]
        pred = self.booster.predict(_flat(x), num_iteration=self.best_iteration)
        return np.asarray(pred, dtype=np.float64).reshape(n, STEPS)

    def save(self, path: Path) -> None:
        path.write_text(
            self.booster.model_to_string(num_iteration=self.best_iteration), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: Path) -> LgbFold:
        booster = lgb.Booster(model_str=path.read_text(encoding="utf-8"))
        return cls(booster=booster, best_iteration=booster.current_iteration(), stop_mae=math.nan)


def fit_lgb(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    u_fit: np.ndarray,
    x_stop: np.ndarray,
    y_stop: np.ndarray,
    u_stop: np.ndarray,
    recipe: RecipeConfig,
    common: CommonConfig,
    seed: int,
) -> LgbFold:
    params = {**common.lgb_params, **recipe.lgb_overrides}
    rounds = int(params.pop("num_boost_round"))
    patience = int(params.pop("early_stopping_rounds"))
    params.update(
        objective="regression_l1" if recipe.loss == "l1" else "regression",
        metric="l1",
        seed=seed,
        verbose=-1,
    )
    fit_rows = row_mask(u_fit, recipe.train_rows).reshape(-1)
    stop_rows = (u_stop == 0).reshape(-1)  # 反復の選択は常に採点対象の時刻の MAE
    train_set = lgb.Dataset(
        _flat(x_fit)[fit_rows],
        y_fit.reshape(-1)[fit_rows],
        feature_name=list(feature_names(recipe.rc_onehot)),
    )
    stop_set = lgb.Dataset(
        _flat(x_stop)[stop_rows], y_stop.reshape(-1)[stop_rows], reference=train_set
    )
    booster = lgb.train(
        params,
        train_set,
        num_boost_round=rounds,
        valid_sets=[stop_set],
        valid_names=["inner"],
        callbacks=[lgb.early_stopping(patience, verbose=False), lgb.log_evaluation(200)],
    )
    best = int(booster.best_iteration) or rounds
    stop_mae = float(booster.best_score["inner"]["l1"])
    return LgbFold(booster=booster, best_iteration=best, stop_mae=stop_mae)


# --- 系列モデル（breath 単位） ---


class BreathRNN(nn.Module):
    """双方向 LSTM を重ね、各時刻の pressure を出す。"""

    def __init__(
        self, n_features: int, hidden: int, layers: int, dropout: float, n_outputs: int = 1
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            n_features,
            hidden,
            num_layers=layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.n_outputs = n_outputs
        self.head = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, n_outputs)
        )

    def forward_all(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, STEPS, n_outputs)。出力 0 が pressure、1 以降は補助の差分（aux_diff）。"""
        out, _ = self.lstm(x)
        return self.head(out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_all(x)[..., 0]


@dataclass
class RnnFold:
    state_dict: dict[str, torch.Tensor]
    standardizer: Standardizer
    arch: dict[str, Any]
    best_epoch: int
    stop_mae: float
    history: list[float]

    def _model(self, device: torch.device) -> BreathRNN:
        model = BreathRNN(**self.arch).to(device)
        model.load_state_dict(self.state_dict)
        model.eval()
        return model

    def predict(self, x: np.ndarray, batch: int = 2048) -> np.ndarray:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = self._model(device)
        xs = self.standardizer.transform(x)
        out: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(xs), batch):
                xb = torch.from_numpy(xs[i : i + batch]).to(device)
                out.append(model(xb).double().cpu().numpy())
        return np.concatenate(out)

    def save(self, path: Path) -> None:
        buf = io.BytesIO()
        torch.save(
            {
                "state_dict": self.state_dict,
                "mean": self.standardizer.mean,
                "std": self.standardizer.std,
                "arch": self.arch,
                "best_epoch": self.best_epoch,
            },
            buf,
        )
        path.write_bytes(buf.getvalue())

    @classmethod
    def load(cls, path: Path) -> RnnFold:
        blob = torch.load(io.BytesIO(path.read_bytes()), map_location="cpu", weights_only=False)
        return cls(
            state_dict=blob["state_dict"],
            standardizer=Standardizer(mean=blob["mean"], std=blob["std"]),
            arch=dict(blob["arch"]),
            best_epoch=int(blob["best_epoch"]),
            stop_mae=math.nan,
            history=[],
        )


def masked_loss(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, loss: str
) -> torch.Tensor:
    err = pred - target
    per = err.abs() if loss == "l1" else err.square()
    return (per * mask).sum() / mask.sum().clamp_min(1.0)


def lag_diff(y: torch.Tensor, k: int) -> torch.Tensor:
    """breath 内の k 時刻の差分 y[t] - y[t-k]。最初の k 時刻は 0（3 位の多タスク損失と同じ定義）。"""
    out = torch.zeros_like(y)
    out[:, k:] = y[:, k:] - y[:, :-k]
    return out


def mixup_batch(
    x: torch.Tensor, y: torch.Tensor, m: torch.Tensor, prob: float, gen: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """各標本をこの確率で、バッチ内の別の標本と半分ずつ混ぜる（3 位の Mixup、k = 0.5）。

    入力（標準化済み。one-hot の R・C も混ぜる）と pressure を混ぜる。損失のマスクは 2 つの標本の
    マスクの積（両方で学習対象の時刻だけ）にする。
    """
    n = x.shape[0]
    pick = (torch.rand(n, generator=gen) < prob).to(x.device)
    partner = torch.randperm(n, generator=gen).to(x.device)
    w = pick.float()[:, None]
    x_mix = x * (1 - 0.5 * w[..., None]) + x[partner] * (0.5 * w[..., None])
    y_mix = y * (1 - 0.5 * w) + y[partner] * (0.5 * w)
    m_mix = torch.where(pick[:, None], m * m[partner], m)
    return x_mix, y_mix, m_mix


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def fit_rnn(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    u_fit: np.ndarray,
    x_stop: np.ndarray,
    y_stop: np.ndarray,
    u_stop: np.ndarray,
    standardizer: Standardizer,
    recipe: RecipeConfig,
    common: CommonConfig,
    seed: int,
    log_prefix: str = "",
) -> RnnFold:
    p = {**common.rnn_params, **recipe.rnn_overrides}
    _seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    arch: dict[str, Any] = {
        "n_features": x_fit.shape[-1],
        "hidden": int(p["hidden"]),
        "layers": int(p["layers"]),
        "dropout": float(p["dropout"]),
        "n_outputs": 1 + recipe.aux_diff,
    }
    model = BreathRNN(**arch).to(device)
    xf = torch.from_numpy(standardizer.transform(x_fit)).to(device)
    yf = torch.from_numpy(y_fit.astype(np.float32)).to(device)
    mf = torch.from_numpy(row_mask(u_fit, recipe.train_rows).astype(np.float32)).to(device)
    xs = torch.from_numpy(standardizer.transform(x_stop)).to(device)
    ys = torch.from_numpy(y_stop.astype(np.float32)).to(device)
    ms = torch.from_numpy((u_stop == 0).astype(np.float32)).to(device)

    epochs, batch = int(p["epochs"]), int(p["batch_size"])
    opt = torch.optim.AdamW(
        model.parameters(), lr=float(p["lr"]), weight_decay=float(p["weight_decay"])
    )
    steps_per_epoch = math.ceil(len(xf) / batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=float(p["lr"]),
        total_steps=epochs * steps_per_epoch,
        pct_start=float(p["warmup_share"]),
    )
    gen = torch.Generator(device="cpu").manual_seed(seed)
    best_mae, best_epoch, best_state = math.inf, -1, None
    history: list[float] = []
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(xf), generator=gen).to(device)
        for i in range(steps_per_epoch):
            idx = order[i * batch : (i + 1) * batch]
            xb, yb, mb = xf[idx], yf[idx], mf[idx]
            if recipe.mixup_prob > 0:
                xb, yb, mb = mixup_batch(xb, yb, mb, recipe.mixup_prob, gen)
            out = model.forward_all(xb)
            targets = [yb, *(lag_diff(yb, k) for k in range(1, recipe.aux_diff + 1))]
            loss = torch.stack(
                [masked_loss(out[..., j], t, mb, recipe.loss) for j, t in enumerate(targets)]
            ).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), float(p["grad_clip"]))
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            preds = torch.cat([model(xs[j : j + 4096]) for j in range(0, len(xs), 4096)])
            mae = float(((preds - ys).abs() * ms).sum() / ms.sum())
        history.append(mae)
        if mae < best_mae:
            best_mae, best_epoch = mae, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch % 10 == 0 or epoch == epochs - 1:
            print(
                f"{log_prefix} epoch {epoch}: inner_mae={mae:.4f} best={best_mae:.4f}@{best_epoch}"
            )
    assert best_state is not None
    return RnnFold(
        state_dict=best_state,
        standardizer=standardizer,
        arch=arch,
        best_epoch=best_epoch,
        stop_mae=best_mae,
        history=history,
    )


def describe_fold(model: LgbFold | RnnFold) -> dict[str, object]:
    if isinstance(model, LgbFold):
        return {"kind": "lgb", "best_iteration": model.best_iteration, "stop_mae": model.stop_mae}
    return {
        "kind": "rnn",
        "best_epoch": model.best_epoch,
        "stop_mae": model.stop_mae,
        "history": [round(v, 5) for v in model.history],
    }


def model_file_name(kind: str, fold: int) -> str:
    return f"model_fold{fold}.txt" if kind == "lgb" else f"model_fold{fold}.pt"


def load_fold_model(kind: str, path: Path) -> LgbFold | RnnFold:
    return LgbFold.load(path) if kind == "lgb" else RnnFold.load(path)


def dumps(obj: object) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=1)


def validate_model_file(path: Path, settings: Any = None) -> dict[str, str]:
    """`ValidatorContract` 用: fold モデルを読み込め、特徴量の数が一致することを確かめる。

    settings: kind（lgb / rnn）と、one-hot の特徴量なら rc_onehot = True。
    """
    if settings is None:
        raise ValueError("validate_model_file には settings（kind）が必要です")
    kind = str(settings["kind"])
    expected = len(feature_names(bool(settings.get("rc_onehot", False))))
    model = load_fold_model(kind, path)
    if isinstance(model, LgbFold):
        n_features = int(model.booster.num_feature())
        if model.booster.num_trees() < 1:
            raise ValueError(f"{path.name}: 木がありません")
    else:
        n_features = int(model.arch["n_features"])
        if not all(torch.isfinite(v).all() for v in model.state_dict.values()):
            raise ValueError(f"{path.name}: 重みに NaN/Inf があります")
    if n_features != expected:
        raise ValueError(f"{path.name}: 特徴量の数 {n_features} が {expected} と違います")
    return {path.name: file_sha256(path)}
