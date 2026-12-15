"""#067 のネットワーク（ImageNet 事前学習 ResNet-18 を共通の幹にする）。"""

from pathlib import Path

import torch
from torch import nn
from torchvision.models import ResNet, resnet18

WEIGHTS_NAME = "resnet18-f37072fd.pth"
WEIGHTS_SHA = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"


def load_imagenet(path: Path | None) -> tuple[ResNet, dict[str, int]]:
    """ResNet-18 を作り、ImageNet 重みを strict で読む。読み込みの過不足を返す（0 件であること）。"""
    model = resnet18()
    report = {"missing": 0, "unexpected": 0, "tensors": 0}
    if path is not None:
        state = torch.load(path, weights_only=True, map_location="cpu")
        result = model.load_state_dict(state, strict=True)
        report = {
            "missing": len(result.missing_keys),
            "unexpected": len(result.unexpected_keys),
            "tensors": len(state),
        }
    return model, report


def adapt_stem(model: ResNet, channels: int) -> None:
    """1 層目を `channels` 入力にする。RGB 重みの平均を複製し、和が保たれるよう 3/channels 倍する。"""
    weight = model.conv1.weight.detach().mean(dim=1, keepdim=True).repeat(1, channels, 1, 1) * (
        3 / channels
    )
    new = nn.Conv2d(channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
    new.weight.data.copy_(weight)
    model.conv1 = new


class Classifier(nn.Module):
    """(B, C, H, W) → (B, outputs, 3) の重症度ロジット。"""

    def __init__(self, channels: int, outputs: int, weights: Path | None) -> None:
        super().__init__()
        trunk, self.load_report = load_imagenet(weights)
        adapt_stem(trunk, channels)
        self.trunk = nn.Sequential(
            trunk.conv1, trunk.bn1, trunk.relu, trunk.maxpool,
            trunk.layer1, trunk.layer2, trunk.layer3, trunk.layer4,
            trunk.avgpool, nn.Flatten(),
        )  # fmt: skip
        self.dropout = nn.Dropout(0.2)
        self.head = nn.Linear(512, outputs * 3)
        self.outputs = outputs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.dropout(self.trunk(x))).view(-1, self.outputs, 3)


class Localizer(nn.Module):
    """Sagittal T2 の中央 3 枚 (B, 3, 384, 384) → 5 レベルのヒートマップ (B, 5, 48, 48)。"""

    def __init__(self, weights: Path | None, levels: int = 5) -> None:
        super().__init__()
        trunk, self.load_report = load_imagenet(weights)
        self.stem = nn.Sequential(trunk.conv1, trunk.bn1, trunk.relu, trunk.maxpool, trunk.layer1)
        self.layer2, self.layer3 = trunk.layer2, trunk.layer3
        self.head = nn.Sequential(
            nn.Conv2d(128 + 256, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, levels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mid = self.layer2(self.stem(x))
        deep = nn.functional.interpolate(self.layer3(mid), size=mid.shape[-2:], mode="bilinear")
        return self.head(torch.cat([mid, deep], dim=1))


def soft_argmax(heatmaps: torch.Tensor, stride: int = 8) -> torch.Tensor:
    """(B, L, h, w) → (B, L, 2) の (x, y)。入力画素単位（セル中心を (i + 0.5) * stride とする）。"""
    b, levels, h, w = heatmaps.shape
    prob = heatmaps.flatten(2).softmax(-1).view(b, levels, h, w)
    xs = (torch.arange(w, device=heatmaps.device, dtype=prob.dtype) + 0.5) * stride
    ys = (torch.arange(h, device=heatmaps.device, dtype=prob.dtype) + 0.5) * stride
    return torch.stack([(prob.sum(2) * xs).sum(-1), (prob.sum(3) * ys).sum(-1)], dim=-1)
