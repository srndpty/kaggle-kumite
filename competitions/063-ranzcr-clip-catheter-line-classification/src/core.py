"""ローカルと提出 Notebook に同じ処理を組み込む。"""

from pathlib import Path

import numpy as np
import torch
from audit import decode
from PIL import Image
from torchvision.models import resnet18


def pixels(content: bytes, uid: str, size: int) -> np.ndarray:
    with decode(content, uid) as image:
        w, h = image.size
        scale = size / max(w, h)
        out = Image.new("RGB", (size, size))
        small = image.resize(
            (max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BILINEAR
        )
        out.paste(small, ((size - small.width) // 2, (size - small.height) // 2))
        return np.asarray(out)


def normalize(x: torch.Tensor) -> torch.Tensor:
    x = x.float() / 255
    return (
        (x - x.new_tensor([0.485, 0.456, 0.406])) / x.new_tensor([0.229, 0.224, 0.225])
    ).permute(0, 3, 1, 2)


def restore(path: Path, fold: int, run: str, size: int) -> torch.nn.Module:
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if (obj["fold"], obj["run"], obj["size"], obj["epoch"]) != (fold, run, size, 5):
        raise ValueError("checkpoint の対応が不正")
    model = resnet18(num_classes=11)
    model.load_state_dict(obj["state"], strict=True)
    if any(not torch.isfinite(t).all() for t in model.state_dict().values()):
        raise ValueError("checkpoint に非有限値")
    return model.eval()


def probabilities(z: torch.Tensor) -> torch.Tensor:
    if z.ndim != 2 or z.shape[1] != 11 or not torch.isfinite(z).all():
        raise ValueError("logit が不正")
    return z.float().sigmoid()


def aggregate(logits: list[torch.Tensor]) -> torch.Tensor:
    if len(logits) != 3:
        raise ValueError("3 fold 必須")
    return torch.stack([probabilities(z) for z in logits]).mean(0)
