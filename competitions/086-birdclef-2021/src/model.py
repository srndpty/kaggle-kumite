"""短い鳥声録音で学習する５秒窓 CNN。"""

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from logging import getLogger
from pathlib import Path
from time import perf_counter

import numpy as np
import soundfile as sf
import torch
from librosa import resample
from numpy.typing import NDArray
from torch import nn

from kumite.audio import Features, SmallCNN

RATE = 32_000
SAMPLES = 5 * RATE
SEED = 42


def build_model(n_classes: int) -> nn.Sequential:
    return nn.Sequential(Features(rate=RATE), SmallCNN(n_classes))


def read_mono(path: Path, start: int = 0, frames: int = -1) -> NDArray[np.float32]:
    with sf.SoundFile(path) as stream:
        rate = stream.samplerate
        stream.seek(start * rate // RATE)
        read_frames = -1 if frames < 0 else (frames * rate + RATE - 1) // RATE
        wave = stream.read(read_frames, dtype="float32", always_2d=True)
    if not len(wave) or not np.isfinite(wave).all():
        raise ValueError(f"Expected finite nonempty audio: {path}")
    mono = wave.mean(axis=1, dtype=np.float32)
    if rate != RATE:
        mono = np.asarray(resample(mono, orig_sr=rate, target_sr=RATE), dtype=np.float32)
    return mono if frames < 0 else mono[:frames]


def fit(
    paths: Sequence[Path],
    targets: NDArray[np.float32],
    *,
    noise: bool,
    device: torch.device,
    epochs: int = 3,
    batch_size: int = 32,
) -> nn.Sequential:
    if not paths or targets.ndim != 2 or len(paths) != len(targets):
        raise ValueError("Expected aligned recordings and targets")
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    noise_rng = np.random.default_rng(SEED + 1)
    model = build_model(targets.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    loss_fn = nn.BCEWithLogitsLoss()
    info = [sf.info(path) for path in paths]
    lengths = [recording.frames * RATE // recording.samplerate for recording in info]
    frequency_weights = np.sqrt(np.arange(1, SAMPLES // 2 + 1))

    def training_wave(item: tuple[int, int, int]) -> NDArray[np.float32]:
        index, offset, seed = item
        wave = read_mono(paths[index], offset, SAMPLES)
        padded = np.pad(wave, (0, SAMPLES - len(wave)))
        if noise:
            white = np.random.default_rng(seed).standard_normal(SAMPLES)
            spectrum = np.fft.rfft(white)
            spectrum[0] = 0
            spectrum[1:] /= frequency_weights
            pink = np.fft.irfft(spectrum, n=SAMPLES)
            padded += (0.1 * np.std(wave) / np.std(pink) * pink).astype(np.float32)
        return padded

    with ThreadPoolExecutor(max_workers=min(8, batch_size)) as workers:
        for epoch in range(epochs):
            started = perf_counter()
            order = rng.permutation(len(paths))
            for start in range(0, len(order), batch_size):
                indices = order[start : start + batch_size]
                jobs = [
                    (
                        int(index),
                        int(rng.integers(max(0, lengths[index] - SAMPLES) + 1)),
                        int(noise_rng.integers(2**32)),
                    )
                    for index in indices
                ]
                batch = np.stack(list(workers.map(training_wave, jobs)))
                optimizer.zero_grad(set_to_none=True)
                logits = model(torch.from_numpy(batch).to(device))
                loss = loss_fn(logits, torch.from_numpy(targets[indices]).to(device))
                loss.backward()
                optimizer.step()
            getLogger(__name__).info(
                "epoch %d/%d: %d recordings in %.1f s",
                epoch + 1,
                epochs,
                len(paths),
                perf_counter() - started,
            )
    return model.eval()


@torch.inference_mode()
def predict(
    model: nn.Module, windows: NDArray[np.float32], device: torch.device
) -> NDArray[np.float32]:
    if windows.ndim != 2 or windows.shape[1] != SAMPLES or not len(windows):
        raise ValueError("Expected nonempty five-second windows")
    chunks = [
        model(torch.from_numpy(windows[start : start + 32]).to(device)).sigmoid().cpu().numpy()
        for start in range(0, len(windows), 32)
    ]
    return np.asarray(np.concatenate(chunks), dtype=np.float32)
