"""短時間窓の CNN と録音単位の弱教師学習。"""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from dataset import RATE, SEED, WINDOW, Dataset, crop
from evaluation import validate_scores
from numpy.typing import NDArray
from torch import nn

from kumite.audio import Features, SmallCNN
from kumite.provenance import file_sha256

STEPS = 1000
WINDOWS_PER_STEP = 16
SOUND_FRACTION = 4
LEARNING_RATE = 0.001


@dataclass(frozen=True)
class Training:
    mil: bool
    strong: bool
    frequency_mask: bool
    steps: int = STEPS
    seed: int = SEED
    windows: int = WINDOWS_PER_STEP
    sound_windows: int = SOUND_FRACTION
    learning_rate: float = LEARNING_RATE


def training_sources(root: Path) -> dict[str, str]:
    files = (
        "competitions/088-birdclef-2026/src/model.py",
        "competitions/088-birdclef-2026/src/dataset.py",
        "competitions/088-birdclef-2026/src/train.py",
        "src/kumite/provenance.py",
        "src/kumite/audio.py",
        "uv.lock",
    )
    return {name: file_sha256(root / name) for name in files}


def require_training_sources(root: Path, saved: object) -> None:
    if saved != training_sources(root):
        raise ValueError("Training source fingerprint differs from CV")


def weak_loss(logits: torch.Tensor, target: torch.Tensor, *, mil: bool) -> torch.Tensor:
    if mil:
        return nn.functional.binary_cross_entropy_with_logits(logits.max(dim=1).values, target)
    return nn.functional.binary_cross_entropy_with_logits(
        logits, target[:, None, :].expand_as(logits)
    )


def mask_band(features: torch.Tensor, rng: np.random.Generator) -> None:
    start = int(rng.integers(0, features.shape[2] - 4 + 1))
    features[:, :, start : start + 4, :] = 0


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
    config: Training,
    device: torch.device,
) -> tuple[nn.Sequential, list[float], dict[str, object]]:
    if config.strong and not len(train_rows):
        raise ValueError("Strong supervision requires annotated training windows")
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    window_rng = np.random.default_rng(config.seed + 1)
    sound_rng = np.random.default_rng(config.seed + 2)
    mask_rng = np.random.default_rng(config.seed + 3)
    model = build(len(data.species)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    criterion = nn.BCEWithLogitsLoss()
    sound_waves: dict[Path, NDArray[np.float32]] = {}
    losses: list[float] = []
    focal_draws: Counter[int] = Counter()
    strong_draws: Counter[int] = Counter()
    for _ in range(config.steps):
        # 録音単位で４窓。強教師の有無にかかわらず同じ窓数で更新する。
        sound_count = config.sound_windows if config.strong else 0
        chosen = rng.integers(len(data.focal), size=config.windows // 4)
        spectra: list[NDArray[np.float32]] = []
        crop_seeds = window_rng.integers(0, 2**32, size=len(chosen))
        n_focal = (config.windows - sound_count) // 4
        focal_draws.update(map(int, chosen[:n_focal]))
        for index, crop_seed in zip(chosen[:n_focal], crop_seeds[:n_focal], strict=True):
            wave = data.read(data.focal[index])
            limit = max(0, len(wave) - WINDOW)
            starts = np.random.default_rng(crop_seed).integers(0, limit + 1, size=4)
            spectra.extend(crop(wave, int(start)) for start in starts)
        focal_count = len(spectra)
        sound_rows = (
            sound_rng.choice(train_rows, size=sound_count, replace=True) if config.strong else []
        )
        strong_draws.update(map(int, sound_rows))
        for row in sound_rows:
            window = data.windows[row]
            if window.path not in sound_waves:
                sound_waves[window.path] = data.read(window.path)
            spectra.append(crop(sound_waves[window.path], window.start * RATE))
        batch = torch.from_numpy(np.stack(spectra)).to(device)
        features = model[0](batch)
        if config.frequency_mask:
            mask_band(features, mask_rng)
        logits = finite(model[1](features), "training logits")
        focal = logits[:focal_count].reshape(-1, 4, len(data.species))
        target = torch.from_numpy(data.focal_targets[chosen[: len(focal)]]).to(device)
        focal_loss = weak_loss(focal, target, mil=config.mil)
        loss = focal_loss
        if config.strong:
            sound_targets = torch.from_numpy(data.targets[sound_rows].astype(np.float32)).to(device)
            loss = (1 - sound_count / config.windows) * focal_loss + (
                sound_count / config.windows
            ) * criterion(logits[focal_count:], sound_targets)
        finite(loss, "training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    focal_by_class = Counter[str]()
    strong_by_class = Counter[str]()
    for index, count in focal_draws.items():
        focal_by_class[data.focal_labels[index]] += count
    for index, count in strong_draws.items():
        for label in data.windows[index].labels:
            strong_by_class[label] += count
    exposure: dict[str, object] = {
        "unique_focal": len(focal_draws),
        "available_focal": len(data.focal),
        "focal_draws_by_recording": {
            data.focal[i].relative_to(data.root).as_posix(): n for i, n in focal_draws.items()
        },
        "focal_draws_by_class": dict(focal_by_class),
        "strong_draws_by_window": {data.ids[i]: n for i, n in strong_draws.items()},
        "strong_draws_by_class": dict(strong_by_class),
        "unseen_focal_classes": len(set(data.focal_labels) - focal_by_class.keys()),
        "classes_without_positive": len(
            set(data.species) - focal_by_class.keys() - strong_by_class.keys()
        ),
    }
    return model.eval(), losses, exposure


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
