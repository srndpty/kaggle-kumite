"""短時間窓の CNN と録音単位の弱教師学習。"""

from pathlib import Path

import numpy as np
import torch
from dataset import RATE, SEED, WINDOW, Dataset, crop
from evaluation import validate_scores
from numpy.typing import NDArray
from torch import nn

from kumite.audio import Features, SmallCNN

STEPS = 1000
WINDOWS_PER_STEP = 16
SOUND_FRACTION = 4
LEARNING_RATE = 0.001


def build(classes: int) -> nn.Sequential:
    return nn.Sequential(Features(rate=RATE), SmallCNN(classes))


def finite(value: torch.Tensor, name: str) -> torch.Tensor:
    if not torch.isfinite(value).all().item():
        raise ValueError(f"Non-finite {name}")
    return value


def fit(
    data: Dataset,
    train_rows: NDArray[np.int64],
    *,
    mil: bool,
    strong: bool,
    device: torch.device,
    steps: int = STEPS,
    frequency_mask: bool = False,
) -> tuple[nn.Sequential, list[float]]:
    if strong and not len(train_rows):
        raise ValueError("Strong supervision requires annotated training windows")
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    window_rng = np.random.default_rng(SEED + 1)
    sound_rng = np.random.default_rng(SEED + 2)
    mask_rng = np.random.default_rng(SEED + 3)
    model = build(len(data.species)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.BCEWithLogitsLoss()
    sound_waves: dict[Path, NDArray[np.float32]] = {}
    losses: list[float] = []
    for _ in range(steps):
        # 録音単位で４窓。強教師の有無にかかわらず同じ窓数で更新する。
        sound_count = SOUND_FRACTION if strong else 0
        chosen = rng.integers(len(data.focal), size=WINDOWS_PER_STEP // 4)
        spectra: list[NDArray[np.float32]] = []
        crop_seeds = window_rng.integers(0, 2**32, size=len(chosen))
        n_focal = (WINDOWS_PER_STEP - sound_count) // 4
        for index, crop_seed in zip(chosen[:n_focal], crop_seeds[:n_focal], strict=True):
            wave = data.read(data.focal[index])
            limit = max(0, len(wave) - WINDOW)
            starts = np.random.default_rng(crop_seed).integers(0, limit + 1, size=4)
            spectra.extend(crop(wave, int(start)) for start in starts)
        focal_count = len(spectra)
        sound_rows = sound_rng.choice(train_rows, size=sound_count, replace=True) if strong else []
        for row in sound_rows:
            window = data.windows[row]
            if window.path not in sound_waves:
                sound_waves[window.path] = data.read(window.path)
            spectra.append(crop(sound_waves[window.path], window.start * RATE))
        batch = torch.from_numpy(np.stack(spectra)).to(device)
        features = model[0](batch)
        if frequency_mask:
            start = int(mask_rng.integers(0, features.shape[2] - 4 + 1))
            features[:, :, start : start + 4, :] = 0
        logits = finite(model[1](features), "training logits")
        focal = logits[:focal_count].reshape(-1, 4, len(data.species))
        target = torch.from_numpy(data.focal_targets[chosen[: len(focal)]]).to(device)
        focal_loss = (
            criterion(focal.max(dim=1).values, target)
            if mil
            else criterion(focal, target[:, None, :].expand_as(focal))
        )
        loss = focal_loss
        if strong:
            sound_targets = torch.from_numpy(data.targets[sound_rows].astype(np.float32)).to(device)
            loss = (1 - sound_count / WINDOWS_PER_STEP) * focal_loss + (
                sound_count / WINDOWS_PER_STEP
            ) * criterion(logits[focal_count:], sound_targets)
        finite(loss, "training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return model.eval(), losses


@torch.inference_mode()
def predict(
    net: nn.Module, windows: NDArray[np.float32], device: torch.device
) -> NDArray[np.float32]:
    if windows.ndim != 2 or windows.shape[1] != WINDOW or not len(windows):
        raise ValueError("Expected five-second waveforms")
    chunks = [
        finite(net(torch.from_numpy(windows[i : i + 16]).to(device)), "inference logits")
        .sigmoid()
        .cpu()
        .numpy()
        for i in range(0, len(windows), 16)
    ]
    scores = np.asarray(np.concatenate(chunks), dtype=np.float32)
    validate_scores((len(windows), scores.shape[1]), scores)
    return scores
