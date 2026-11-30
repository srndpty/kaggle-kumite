"""小型４段 U-Net。"""

import torch
from torch import nn
from torch.nn import functional as F


def block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        channels = (16, 32, 64, 128, 256)
        self.down = nn.ModuleList(
            block(a, b) for a, b in zip((3, *channels[:-1]), channels, strict=True)
        )
        self.up = nn.ModuleList(
            block(a + b, b) for a, b in zip(channels[:0:-1], channels[-2::-1], strict=True)
        )
        self.head = nn.Conv2d(16, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips: list[torch.Tensor] = []
        for layer in self.down[:-1]:
            x = layer(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.down[-1](x)
        for layer, skip in zip(self.up, reversed(skips), strict=True):
            x = layer(torch.cat((F.interpolate(x, scale_factor=2, mode="nearest"), skip), dim=1))
        return self.head(x)
