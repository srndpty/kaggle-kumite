"""記事ごとの 62 日をまとめて出力する MLP（P6。2 位の公開コードの着眼点を自分の CV に移したもの）。

入力は記事単位の水準（週ごとの中央値・長い窓の中央値・曜日別の水準・前年同期の週・種別）、出力は
log1p(閲覧数) − log1p(直近 56 日の中央値) の 62 日分。GBDT と同じ内側の起点で学習・早期打ち切り・再学習を
行い、seed を変えたモデルの平均を取る。損失は L1 か、残差 1 で頭打ちにした L1（SMAPE の飽和に近い形）。
エポック数を選ぶ指標も学習損失と同じにする（頭打ち L1 で学習するモデルは、頭打ち L1 で選ぶ）。
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from data import GAP_DAYS, HORIZON_DAYS
from features import (
    ACCESSES,
    AGENTS,
    BASE_WINDOW,
    LEVEL_WINDOWS,
    PROJECTS,
    base_level,
    horizon_steps,
    nanmedian_last,
    weekday_medians,
    window_median,
    year_ago_features,
)
from torch import nn

N_WEEKS = BASE_WINDOW // 7
RESIDUAL_LIMIT = 5.0  # 入力の外れ値を収める幅（log1p の差）
LOSSES = ("l1", "clipped_l1")


def page_matrix(
    values: np.ndarray, last_day: pd.Timestamp, horizon: pd.DatetimeIndex, codes: np.ndarray
) -> np.ndarray:
    """(記事, 特徴) の float32 行列。欠損は 0 にし、欠損の印を別の列に持つ。"""
    base = np.log1p(base_level(values))[:, None]
    recent = values[:, -BASE_WINDOW:]
    weeks = nanmedian_last(recent.reshape(len(values), N_WEEKS, 7))
    levels = np.column_stack([window_median(values, w) for w in LEVEL_WINDOWS])
    # 出力の先頭の曜日に合わせて並べ替え、列 k がいつも「予測日 k, k+7, ...」の曜日になるようにする
    order = (int(horizon.day_of_week[0]) + np.arange(7)) % 7
    weekdays = weekday_medians(values, last_day)[:, order]
    year = np.concatenate(year_ago_features(values, horizon_steps(last_day, horizon)), axis=1)
    relative = np.concatenate(
        [np.log1p(np.concatenate([weeks, levels, weekdays], axis=1)) - base, year], axis=1
    )
    logs = np.log1p(recent)
    count = np.maximum((~np.isnan(logs)).sum(1), 1)
    filled = np.where(np.isnan(logs), base, logs)
    spread = np.abs(filled - base).sum(1) / count
    onehot = np.concatenate(
        [
            np.eye(size)[codes[:, j]]
            for j, size in enumerate((len(PROJECTS), len(ACCESSES), len(AGENTS)))
        ],
        axis=1,
    )
    start = np.tile(np.eye(7)[order[0]], (len(values), 1))
    x = np.concatenate(
        [
            base / 5.0 - 1.0,
            np.clip(np.nan_to_num(relative, nan=0.0), -RESIDUAL_LIMIT, RESIDUAL_LIMIT),
            np.isnan(year[:, ::31]),
            spread[:, None],
            (recent == 0).mean(1, keepdims=True),
            np.isnan(recent).mean(1, keepdims=True),
            onehot,
            start,
        ],
        axis=1,
    )
    return x.astype(np.float32)


def n_page_inputs() -> int:
    """`page_matrix` の列数。値にも記事数にも依存しない。"""
    last = pd.Timestamp("2017-01-01")
    horizon = pd.date_range(last + pd.Timedelta(days=GAP_DAYS + 1), periods=HORIZON_DAYS)
    empty = np.zeros((1, BASE_WINDOW))
    return page_matrix(empty, last, horizon, np.zeros((1, 3), dtype=np.int64)).shape[1]


class Net(nn.Module):
    def __init__(self, n_inputs: int, n_outputs: int, hidden: int, dropout: float) -> None:
        super().__init__()

        def block(size: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(size, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout)
            )

        self.first = block(n_inputs)
        self.second = block(n_inputs + hidden)
        self.third = block(n_inputs + hidden)
        self.head = nn.Linear(hidden, n_outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.first(x)
        h = self.second(torch.cat([x, h], dim=1))
        h = self.third(torch.cat([x, h], dim=1))
        return self.head(h)


def masked_loss(pred: torch.Tensor, y: torch.Tensor, loss: str) -> torch.Tensor:
    """正解が NaN のセルを除いた平均。clipped_l1 は残差の絶対値を 1 で頭打ちにする。"""
    if loss not in LOSSES:
        raise ValueError(f"未知の損失です: {loss!r}")
    mask = ~torch.isnan(y)
    err = (pred - torch.nan_to_num(y)).abs()
    if loss == "clipped_l1":
        err = err.clamp(max=1.0)
    return (err * mask).sum() / mask.sum().clamp(min=1)


@dataclass(frozen=True)
class Block:
    """内側の起点から作った学習例。目的変数は log1p(閲覧数) − log1p(直近 56 日の中央値)。"""

    x: np.ndarray  # (m, f) float32
    y: np.ndarray  # float32。GBDT は (m,)、MLP は (m, 62) で学習に使わないセルが NaN


def _arch(block: Block, params: dict[str, Any]) -> dict[str, Any]:
    return {
        "n_inputs": block.x.shape[1],
        "n_outputs": block.y.shape[1],
        "hidden": int(params["hidden"]),
        "dropout": float(params["dropout"]),
    }


@dataclass(frozen=True)
class MlpEnsemble:
    """seed の違う MLP の重み。予測は CPU で行い、log1p 残差を平均する。"""

    arch: dict[str, Any]
    states: list[dict[str, torch.Tensor]]

    def predict(self, x: np.ndarray) -> np.ndarray:
        inputs = torch.from_numpy(x)
        total = np.zeros((len(x), int(self.arch["n_outputs"])))
        for state in self.states:
            net = Net(**self.arch)
            net.load_state_dict(state)
            net.eval()
            with torch.no_grad():
                parts = [net(part) for part in inputs.split(8192)]
            total += torch.cat(parts).numpy().astype(np.float64) / len(self.states)
        return total

    def save(self, path: Path) -> None:
        torch.save({"arch": self.arch, "states": self.states}, path)

    @staticmethod
    def load(path: Path) -> MlpEnsemble:
        raw = torch.load(path, map_location="cpu", weights_only=True)
        return MlpEnsemble(raw["arch"], raw["states"])


def _train(
    fit: Block,
    stop: Block | None,
    loss: str,
    params: dict[str, Any],
    seed: int,
    epochs: int,
) -> tuple[dict[str, torch.Tensor], int, list[float]]:
    """1 モデルの学習。stop があれば、その損失が最小のエポックの重みと番号を返す。

    学習率は 1 サイクルで最大エポック数に合わせて下げる。再学習（stop なし）でも同じ学習率の
    予定表を使い、選んだエポックで止める。
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    net = Net(**_arch(fit, params)).to(device)
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=float(params["lr"]), weight_decay=float(params["weight_decay"])
    )
    x, y = torch.from_numpy(fit.x).to(device), torch.from_numpy(fit.y).to(device)
    batch = int(params["batch_size"])
    steps = -(-len(x) // batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=float(params["lr"]), total_steps=steps * int(params["epochs"])
    )
    generator = torch.Generator().manual_seed(seed)
    best_state, best_epoch, best = copy.deepcopy(net.state_dict()), epochs, np.inf
    history: list[float] = []
    for epoch in range(1, epochs + 1):
        net.train()
        for rows in torch.randperm(len(x), generator=generator).to(device).split(batch):
            optimizer.zero_grad(set_to_none=True)
            masked_loss(net(x[rows]), y[rows], loss).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            schedule.step()
        if stop is not None:
            net.eval()
            with torch.no_grad():
                pred = torch.cat([net(p.to(device)) for p in torch.from_numpy(stop.x).split(16384)])
                value = float(masked_loss(pred, torch.from_numpy(stop.y).to(device), loss))
            history.append(round(value, 5))
            if value < best:
                best, best_epoch = value, epoch
    if stop is None:
        best_state = copy.deepcopy(net.state_dict())
    return {k: v.detach().cpu() for k, v in best_state.items()}, best_epoch, history


def fit_ensemble(
    fit: Block,
    stop: Block,
    refit: Block,
    loss: str,
    params: dict[str, Any],
    seed: int,
) -> tuple[MlpEnsemble, dict[str, object]]:
    """エポック数を最も新しい内側の起点で決め（1 seed）、その数で seed を変えて再学習する。"""
    max_epochs = int(params["epochs"])
    _, best_epoch, history = _train(fit, stop, loss, params, seed, max_epochs)
    states = [
        _train(refit, None, loss, params, seed + 1 + k, best_epoch)[0]
        for k in range(int(params["n_seeds"]))
    ]
    return MlpEnsemble(_arch(refit, params), states), {
        "best_epoch": best_epoch,
        "stop_loss": min(history),
        "stop_loss_by_epoch": history,
    }
