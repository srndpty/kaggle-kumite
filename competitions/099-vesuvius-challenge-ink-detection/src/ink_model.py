"""099 の固定学習条件と RAM 上のタイル推論。"""

from collections.abc import Iterator
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from fragments import VerifiedFragment
from ink import SEED, TILE_SIZE, stitch, tile_windows
from torch import nn
from torch.nn import functional as F

from kumite.unet import UNet

BATCH = 8
STEPS = 384
LR = 0.001
Window = tuple[int, int, int, int]


@dataclass(frozen=True)
class Recipe:
    depth: int
    conv3d: bool = False
    flip: bool = False


RECIPES = {"E00": Recipe(1), "E01": Recipe(9), "E02": Recipe(17), "E03": Recipe(9, True)}


def network(recipe: Recipe) -> nn.Module:
    model = UNet()
    first = model.down[0]
    assert isinstance(first, nn.Sequential)
    first[0] = nn.Conv2d(recipe.depth, 16, 3, padding=1, bias=False)
    model.to(memory_format=torch.channels_last)
    if recipe.conv3d:
        return nn.Sequential(
            nn.Unflatten(1, (1, recipe.depth)),
            nn.Conv3d(1, 1, (3, 1, 1), padding=(1, 0, 0), bias=False),
            nn.Flatten(1, 2),
            model,
        )
    return model


def load_volume(fragment: VerifiedFragment, depth: int, shape: tuple[int, int]) -> np.ndarray:
    volume = np.empty((depth, *shape), dtype=np.uint16)
    for channel, index in enumerate(range(32 - depth // 2, 33 + depth // 2)):
        volume[channel] = fragment.read_slice(index, shape)
    return volume


def windows(valid: np.ndarray) -> list[Window]:
    return [
        window
        for window in tile_windows(valid.shape)
        if valid[window[0] : window[2], window[1] : window[3]].any()
    ]


def crop(array: np.ndarray, window: Window) -> np.ndarray:
    y, x, bottom, right = window
    result = np.zeros((*array.shape[:-2], TILE_SIZE, TILE_SIZE), dtype=array.dtype)
    result[..., : bottom - y, : right - x] = array[..., y:bottom, x:right]
    return result


def inputs(volume: np.ndarray, group: list[Window], device: str) -> torch.Tensor:
    values = np.stack([crop(volume, window) for window in group]).astype(np.float32)
    return torch.from_numpy(values).to(device).div_(65535.0)


def fit(
    sources: list[tuple[np.ndarray, np.ndarray, np.ndarray]], recipe: Recipe
) -> tuple[nn.Module, dict[str, float | int]]:
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    device = "cuda"
    torch.cuda.reset_peak_memory_stats()
    began = perf_counter()
    model = network(recipe).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    choices = [
        (index, window) for index, (_, valid, _) in enumerate(sources) for window in windows(valid)
    ]
    for _ in range(STEPS):
        batch = [choices[index] for index in rng.integers(len(choices), size=BATCH)]
        values = np.stack([crop(sources[index][0], window) for index, window in batch]).astype(
            np.float32
        )
        x = torch.from_numpy(values).to(device).div_(65535.0)
        valid = torch.from_numpy(
            np.stack([crop(sources[index][1], window) for index, window in batch])
        ).to(device)
        labels = torch.from_numpy(
            np.stack([crop(sources[index][2], window) for index, window in batch])
        ).to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device, dtype=torch.bfloat16):
            logits = model(x).squeeze(1)
            loss = (
                F.binary_cross_entropy_with_logits(logits, labels.float(), reduction="none") * valid
            ).sum() / valid.sum()
        if not torch.isfinite(loss).item():
            raise ValueError("学習損失が非有限です")
        loss.backward()
        optimizer.step()
    torch.cuda.synchronize()
    return model.eval(), {
        "training_sec": perf_counter() - began,
        "peak_vram_mib": torch.cuda.max_memory_allocated() / 1024**2,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
    }


@torch.inference_mode()
def probabilities(model: nn.Module, x: torch.Tensor, flip: bool) -> np.ndarray:
    logits = model(x).float()
    if not torch.isfinite(logits).all().item():
        raise ValueError("ロジットが非有限です")
    result = logits.sigmoid()
    if flip:
        reversed_logits = model(x.flip((-1,))).float()
        if not torch.isfinite(reversed_logits).all().item():
            raise ValueError("反転ロジットが非有限です")
        result = (result + reversed_logits.sigmoid().flip((-1,))) / 2
    return result.squeeze(1).cpu().numpy()


def infer(
    model: nn.Module, volume: np.ndarray, valid: np.ndarray, recipe: Recipe, device: str = "cuda"
) -> np.ndarray:
    expected = windows(valid)

    def batches() -> Iterator[tuple[Window, np.ndarray]]:
        for offset in range(0, len(expected), BATCH):
            group = expected[offset : offset + BATCH]
            values = probabilities(model, inputs(volume, group, device), recipe.flip)
            for window, value in zip(group, values, strict=True):
                y, x, bottom, right = window
                yield window, value[: bottom - y, : right - x]

    return stitch(valid, batches())
