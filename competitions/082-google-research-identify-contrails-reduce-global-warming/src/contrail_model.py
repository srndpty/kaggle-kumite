"""9 チャネルを受け取る軽量 U-Net。"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Settings:
    context: bool = False
    differences: bool = False
    soft_dice: bool = False
    soft_labels: bool = False
    size: int = 256
    seed: int = 82
    epochs: int = 2
    batch: int = 16
    learning_rate: float = 0.001
    threshold: float = 0.5


TRIALS = {
    "E00": Settings(),
    "E01": Settings(context=True),
    "E02": Settings(differences=True),
    "E03": Settings(soft_dice=True),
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
        self.down1 = block(9, 16)
        self.down2 = block(16, 32)
        self.bottom = block(32, 64)
        self.up2 = block(96, 32)
        self.up1 = block(48, 16)
        self.output = nn.Conv2d(16, 1, 1)

    def forward(self, images: Tensor) -> Tensor:
        first = self.down1(images)
        second = self.down2(F.max_pool2d(first, 2))
        bottom = self.bottom(F.max_pool2d(second, 2))
        up = self.up2(torch.cat((F.interpolate(bottom, scale_factor=2), second), dim=1))
        return self.output(self.up1(torch.cat((F.interpolate(up, scale_factor=2), first), dim=1)))


def finite(value: Tensor, what: str) -> Tensor:
    if not torch.isfinite(value).all():
        raise ValueError(f"Non-finite {what}")
    return value


def loss(logits: Tensor, target: Tensor, config: Settings) -> Tensor:
    logits = finite(logits, "training logits")
    result = F.binary_cross_entropy_with_logits(logits, target)
    if config.soft_dice:
        probability = logits.float().sigmoid()
        intersection = (probability * target).sum(dim=(1, 2, 3))
        area = (probability + target).sum(dim=(1, 2, 3))
        result += 1 - ((2 * intersection + 1) / (area + 1)).mean()
    return finite(result, "training loss")


def probability(network: UNet, images: Tensor, config: Settings) -> Tensor:
    if config.size != images.shape[-1]:
        images = F.interpolate(
            images, size=(config.size, config.size), mode="bilinear", align_corners=False
        )
    return finite(network(images), "inference logits").sigmoid()
