"""中心スライスまたは前後の文脈を入力する軽量 U-Net。"""

from dataclasses import dataclass
from io import BytesIO

import numpy as np
import torch
from gi_data import CLASSES, Slice, checked_bytes, decode_rle, neighbors
from PIL import Image
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Settings:
    size: int = 256
    context: bool = False
    soft_dice: bool = False
    seed: int = 80
    epochs: int = 4
    batch: int = 16
    learning_rate: float = 0.001
    threshold: float = 0.5
    suppress_isolated: bool = False


TRIALS = {
    "E00": Settings(),
    "E01": Settings(context=True),
    "E02": Settings(soft_dice=True),
    "E03": Settings(size=320),
}


def block(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1),
        nn.GroupNorm(4, outputs),
        nn.ReLU(inplace=True),
        nn.Conv2d(outputs, outputs, 3, padding=1),
        nn.GroupNorm(4, outputs),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.down1 = block(3, 16)
        self.down2 = block(16, 32)
        self.center = block(32, 64)
        self.up2 = block(96, 32)
        self.up1 = block(48, 16)
        self.output = nn.Conv2d(16, len(CLASSES), 1)

    def forward(self, images: Tensor) -> Tensor:
        first = self.down1(images)
        second = self.down2(F.max_pool2d(first, 2))
        center = self.center(F.max_pool2d(second, 2))
        up = self.up2(torch.cat((F.interpolate(center, scale_factor=2), second), dim=1))
        return self.output(self.up1(torch.cat((F.interpolate(up, scale_factor=2), first), dim=1)))


def input_image(
    scan: Slice,
    scans: dict[str, Slice],
    config: Settings,
    image_hashes: dict[str, str] | None = None,
) -> Tensor:
    inputs = neighbors(scan, scans) if config.context else (scan,)
    channels: list[Tensor] = []
    for item in inputs:
        payload = (
            item.path.read_bytes()
            if image_hashes is None
            else checked_bytes(item.path, image_hashes[item.key])
        )
        with Image.open(BytesIO(payload)) as image:
            if image.size != (item.width, item.height):
                raise ValueError(f"画像寸法とファイル名が一致しません: {item.path}")
            pixels = np.array(image, dtype=np.float32)
        if pixels.ndim != 2:
            raise ValueError(f"単一チャネルの画像が必要です: {item.path}")
        channels.append(torch.from_numpy(pixels / max(float(pixels.max()), 1.0)))
    if len(channels) == 1:
        channels *= 3
    # 各スライスは撮像時の寸法から独立にリサイズする。
    return torch.cat(
        [
            F.interpolate(
                channel[None, None],
                (config.size, config.size),
                mode="bilinear",
                align_corners=False,
            )[0]
            for channel in channels
        ]
    )


def target_image(scan: Slice, labels: dict[tuple[str, str], str], size: int) -> Tensor:
    masks = np.stack(
        [decode_rle(labels[scan.key, name], scan.height, scan.width) for name in CLASSES]
    )
    return F.interpolate(torch.from_numpy(masks).float()[None], (size, size))[0]


def loss(logits: Tensor, target: Tensor, config: Settings) -> Tensor:
    bce = F.binary_cross_entropy_with_logits(require_finite(logits, "training logits"), target)
    if not config.soft_dice:
        return bce
    probability = logits.sigmoid()
    overlap = (probability * target).sum(dim=(0, 2, 3))
    area = (probability + target).sum(dim=(0, 2, 3))
    return bce + 1 - ((2 * overlap + 1) / (area + 1)).mean()


def require_finite(value: Tensor, name: str) -> Tensor:
    if not torch.isfinite(value).all():
        raise ValueError(f"Non-finite {name}")
    return value


def probabilities(logits: Tensor) -> Tensor:
    return require_finite(logits, "logits").sigmoid()


def resize_prediction(probability: Tensor, scan: Slice) -> Tensor:
    if not torch.isfinite(probability).all() or (probability < 0).any() or (probability > 1).any():
        raise ValueError(f"予測確率が不正です: {scan.key}")
    return F.interpolate(
        probability[None], (scan.height, scan.width), mode="bilinear", align_corners=False
    )[0]
