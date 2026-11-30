"""４段 U-Net、固定更新回数の学習と元解像度の予測。"""

import numpy as np
import torch
from data import NATIVE, SEED
from torch import nn
from torch.nn import functional as F

from kumite.unet import UNet as UNet
from kumite.unet import block as block

BATCH = 8
EPOCHS = 8
LR = 0.001


def fit(
    images: np.ndarray, masks: np.ndarray, train: np.ndarray, trial: str, device: torch.device
) -> UNet:
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = UNet().to(device).to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    x = torch.as_tensor(images[train], device=device).permute(0, 3, 1, 2)
    y = torch.as_tensor(masks[train], device=device)
    for epoch in range(EPOCHS):
        losses = []
        for batch in np.array_split(rng.permutation(len(train)), (len(train) + BATCH - 1) // BATCH):
            ids = torch.as_tensor(batch, device=device)
            target = y[ids, None].float()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(x[ids].float().contiguous(memory_format=torch.channels_last) / 255)
            logits = logits.float()
            loss = F.binary_cross_entropy_with_logits(logits, target)
            if trial == "E03":
                probabilities = logits.sigmoid()
                overlap = (probabilities * target).sum(dim=(1, 2, 3))
                mass = (probabilities + target).sum(dim=(1, 2, 3))
                loss = (loss + (1 - (2 * overlap + 1) / (mass + 1)).mean()) / 2
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        metrics = torch.stack(losses)
        require_finite(metrics, "学習損失")
        print(f"epoch {epoch + 1}/{EPOCHS}: {metrics.mean().item():.6f}", flush=True)
    return model.eval()


def fold_indices(folds: np.ndarray, fold: int) -> tuple[np.ndarray, np.ndarray]:
    return np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)


def fit_fold(
    images: np.ndarray,
    masks: np.ndarray,
    folds: np.ndarray,
    fold: int,
    trial: str,
    device: torch.device,
) -> UNet:
    train, _ = fold_indices(folds, fold)
    return fit(images, masks, train, trial, device)


def require_finite(values: torch.Tensor, name: str) -> torch.Tensor:
    if not torch.isfinite(values).all():
        raise ValueError(f"{name}に非有限値があります")
    return values


def probabilities(model: nn.Module, x: torch.Tensor, flip: bool) -> torch.Tensor:
    original = require_finite(model(x).float(), "推論 logits").sigmoid()
    if flip:
        return (
            original + require_finite(model(x.flip(-1)).float(), "反転 logits").sigmoid().flip(-1)
        ) / 2
    return original


def restore(probability: torch.Tensor, shape: tuple[int, int] = NATIVE) -> torch.Tensor:
    return (
        F.interpolate(
            require_finite(probability, "予測確率"),
            size=shape,
            mode="bilinear",
            align_corners=False,
        )
        >= 0.5
    )


@torch.inference_mode()
def predict(models: list[UNet], images: np.ndarray, flip: bool, device: torch.device) -> np.ndarray:
    x = torch.as_tensor(images, device=device).permute(0, 3, 1, 2).float() / 255
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        combined = torch.stack([probabilities(model, x, flip) for model in models]).mean(dim=0)
    return restore(combined)[:, 0].cpu().numpy()
