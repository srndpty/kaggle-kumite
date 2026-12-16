"""#095 のモデル定義（解析解 Ridge 回帰・Correlation Loss MLP）とシリアライズ。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class RidgeWeights:
    coef: np.ndarray  # (n_features, n_targets) float32
    intercept: np.ndarray  # (n_targets,) float32


def fit_ridge(x_train: np.ndarray, y_train: np.ndarray, *, alpha: float = 100.0) -> RidgeWeights:
    """Cholesky 分解による高速・決定的なマルチ出力 Ridge 回帰。"""
    x = np.asarray(x_train, dtype=np.float64)
    y = np.asarray(y_train, dtype=np.float64)
    x_mean = x.mean(axis=0)
    y_mean = y.mean(axis=0)
    xc = x - x_mean
    yc = y - y_mean

    gram = xc.T @ xc
    gram[np.diag_indices_from(gram)] += float(alpha)
    rhs = xc.T @ yc
    coef = np.linalg.solve(gram, rhs)
    intercept = y_mean - x_mean @ coef
    return RidgeWeights(
        coef=coef.astype(np.float32),
        intercept=intercept.astype(np.float32),
    )


def predict_ridge(weights: RidgeWeights, x: np.ndarray) -> np.ndarray:
    return (np.asarray(x, dtype=np.float32) @ weights.coef + weights.intercept[None, :]).astype(
        np.float32, copy=False
    )


class ResidualMLP(nn.Module):
    """残差接続付き 2 層 MLP（LayerNorm + SiLU + Dropout）。"""

    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 512, dropout: float = 0.15):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.act = nn.SiLU()
        self.head = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = self.act(h + self.block(h))
        return self.head(h)


def row_correlation_loss(
    pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8
) -> torch.Tensor:
    """1 - 行単位 Pearson 相関の平均（勾配安定化のため eps を付与）。"""
    pc = pred - pred.mean(dim=1, keepdim=True)
    tc = target - target.mean(dim=1, keepdim=True)
    num = (pc * tc).sum(dim=1)
    denom = torch.sqrt((pc * pc).sum(dim=1).clamp_min(eps) * (tc * tc).sum(dim=1).clamp_min(eps))
    return (1.0 - num / denom).mean()


@dataclass(frozen=True)
class MLPConfig:
    hidden_dim: int = 512
    dropout: float = 0.15
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 512
    epochs: int = 12
    loss: str = "corr"  # "corr" or "mse"


def fit_mlp(
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    config: MLPConfig,
    seed: int,
    device: str | None = None,
) -> dict[str, torch.Tensor]:
    """外側学習行のみで固定エポック学習し、CPU state_dict を返す（外側検証ラベル不使用）。"""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    dev = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    x_t = torch.from_numpy(np.ascontiguousarray(x_train, dtype=np.float32))
    y_t = torch.from_numpy(np.ascontiguousarray(y_train, dtype=np.float32))

    model = ResidualMLP(x_t.shape[1], y_t.shape[1], config.hidden_dim, config.dropout).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, config.epochs))

    n = x_t.shape[0]
    gen = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(config.epochs):
        perm = torch.randperm(n, generator=gen)
        for start in range(0, n, config.batch_size):
            idx = perm[start : start + config.batch_size]
            xb = x_t[idx].to(dev, non_blocking=True)
            yb = y_t[idx].to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            pred = model(xb)
            if config.loss == "corr":
                loss = row_correlation_loss(pred, yb)
            elif config.loss == "mse":
                loss = nn.functional.mse_loss(pred, yb)
            else:
                raise ValueError(f"未知の損失関数: {config.loss}")
            loss.backward()
            opt.step()
        sched.step()

    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def predict_mlp(
    state_dict: dict[str, torch.Tensor],
    x: np.ndarray,
    *,
    in_dim: int,
    out_dim: int,
    config: MLPConfig,
    batch_size: int = 2048,
    device: str | None = None,
) -> np.ndarray:
    dev = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = ResidualMLP(in_dim, out_dim, config.hidden_dim, config.dropout).to(dev)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    x_t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
    outs: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, x_t.shape[0], batch_size):
            xb = x_t[start : start + batch_size].to(dev, non_blocking=True)
            outs.append(model(xb).cpu().numpy())
    return np.vstack(outs).astype(np.float32, copy=False)
