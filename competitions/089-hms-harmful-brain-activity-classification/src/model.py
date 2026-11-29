"""学習と Notebook 推論が共有する CNN と正規化。"""

import numpy as np
import torch
from torch import nn

BATCH = 32
EPOCHS = 12
LR = 0.001
WIDTHS = (32, 64, 128)


def network() -> nn.Sequential:
    layers: list[nn.Module] = []
    channels = 4
    for width in WIDTHS:
        layers.extend(
            (
                nn.Conv2d(channels, width, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(),
            )
        )
        channels = width
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(WIDTHS[-1], 6))


def validate_statistics(mean: torch.Tensor, scale: torch.Tensor) -> None:
    if (
        mean.shape != (4,)
        or scale.shape != (4,)
        or not torch.isfinite(mean).all()
        or not torch.isfinite(scale).all()
        or not (scale > 0).all()
    ):
        raise ValueError("正規化統計量が不正です")


def normalize(x: torch.Tensor, mean: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    standardized = (x - mean[None, :, None, None]) / scale[None, :, None, None]
    return torch.where(torch.isnan(x), 0, standardized)


def statistics(frames: np.ndarray, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    count, total, squares = (np.zeros(4) for _ in range(3))
    for start in range(0, len(indices), BATCH):
        block = frames[indices[start : start + BATCH]]
        mask = np.isfinite(block)
        values = np.where(mask, block, 0)
        count += mask.sum(axis=(0, 2, 3))
        total += values.sum(axis=(0, 2, 3), dtype=np.float64)
        squares += (values * values).sum(axis=(0, 2, 3), dtype=np.float64)
    safe = np.maximum(count, 1)
    mean = total / safe
    scale = np.sqrt(np.maximum(squares / safe - mean**2, 0))
    if not np.isfinite(mean).all() or not np.isfinite(scale).all():
        raise ValueError("学習データから非有限の正規化統計量が計算されました")
    return mean.astype(np.float32), np.where(scale > 1e-6, scale, 1).astype(np.float32)
