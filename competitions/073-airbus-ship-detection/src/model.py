"""船マスクと船有無の固定設定学習。"""

import sys
from hashlib import sha256
from inspect import getsource
from pathlib import Path

import numpy as np
import torch
from masks import NATIVE, components
from prepare import SEED
from separate import split_touching
from torch import nn
from torch.nn import functional as F

from kumite.paths import REPO_ROOT
from kumite.provenance import file_sha256
from kumite.unet import UNet, block

EPOCHS = 8
LR = 0.001
SEG_BATCH = 16
GATE_BATCH = 32


def classifier() -> nn.Sequential:
    layers: list[nn.Module] = []
    channels = 3
    for width in (16, 32, 64):
        layers.extend(
            (
                nn.Conv2d(channels, width, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(),
                nn.MaxPool2d(2),
            )
        )
        channels = width
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 1))


def fit(
    images: np.ndarray,
    masks: np.ndarray,
    presence: np.ndarray,
    indices: np.ndarray,
    device: torch.device,
    *,
    gate: bool = False,
) -> nn.Module:
    torch.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True
    rng = np.random.default_rng(SEED)
    model = (classifier() if gate else UNet()).to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    batch_size = GATE_BATCH if gate else SEG_BATCH
    x = torch.from_numpy(images[indices]).to(device).permute(0, 3, 1, 2)
    y = torch.from_numpy((presence if gate else masks)[indices]).to(device)
    for epoch in range(EPOCHS):
        order = rng.permutation(len(indices))
        losses = []
        for start in range(0, len(order), batch_size):
            ids = torch.as_tensor(order[start : start + batch_size], device=device)
            target = y[ids, None].float()
            batch = x[ids].float().contiguous(memory_format=torch.channels_last) / 255
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(batch)
            logits = logits.float()
            loss = F.binary_cross_entropy_with_logits(logits, target)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        average = torch.stack(losses).mean().item()
        if not np.isfinite(average):
            raise ValueError("学習損失が有限値ではありません")
        print("gate" if gate else "BCE", epoch + 1, average, flush=True)
    return model.eval()


def training_contract(
    identity: str, split_hash: str, device: torch.device, *, gate: bool
) -> dict[str, object]:
    functions = (fit, classifier) if gate else (fit, UNet, block)
    return {
        "data": identity,
        "split": split_hash,
        "source": sha256("\n".join(map(getsource, functions)).encode()).hexdigest(),
        "lock": file_sha256(REPO_ROOT / "uv.lock"),
        "kind": "gate" if gate else "segmentation",
        "seed": SEED,
        "batch": GATE_BATCH if gate else SEG_BATCH,
        "epochs": EPOCHS,
        "lr": LR,
        "environment": {
            "device": str(device),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "deterministic": torch.are_deterministic_algorithms_enabled(),
            "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
        },
    }


def probability_from_logits(logits: torch.Tensor) -> torch.Tensor:
    logits = logits.float()
    if not torch.isfinite(logits).all():
        raise ValueError("非有限の logit")
    return logits.sigmoid()


def restore(p: torch.Tensor, shape: tuple[int, int] = NATIVE) -> torch.Tensor:
    return F.interpolate(p, size=shape, mode="bilinear", align_corners=False)


def model_probability(model: nn.Module, x: torch.Tensor, flip: bool) -> torch.Tensor:
    probability = restore(probability_from_logits(model(x)))
    if flip:
        flipped = probability_from_logits(model(x.flip(-1))).flip(-1)
        probability = (probability + restore(flipped)) / 2
    return probability


@torch.inference_mode()
def predict(
    models: list[nn.Module],
    gates: list[nn.Module],
    images: np.ndarray,
    device: torch.device,
    *,
    flip: bool = False,
    minimum: int = 1,
    split: bool = False,
) -> list[list[str]]:
    x = torch.from_numpy(images.copy()).to(device).permute(0, 3, 1, 2).float() / 255
    x = x.contiguous(memory_format=torch.channels_last)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        p = torch.stack([model_probability(model, x, flip) for model in models]).mean(0)
        confidence = (
            torch.stack([probability_from_logits(model(x)) for model in gates]).mean(0)
            if gates
            else None
        )
    if not torch.isfinite(p).all() or (
        confidence is not None and not torch.isfinite(confidence).all()
    ):
        raise ValueError("非有限の予測")
    if confidence is not None:
        p[confidence[:, 0] < 0.5] = 0
    return [
        (split_touching(mask) if split else components(mask, minimum)) if mask.any() else []
        for mask in (p[:, 0] >= 0.5).cpu().numpy()
    ]


def save(model: nn.Module, path: Path) -> None:
    torch.save({name: value.cpu() for name, value in model.state_dict().items()}, path)


def load(path: Path, device: torch.device, *, gate: bool = False) -> nn.Module:
    model = (classifier() if gate else UNet()).to(device).to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(path, weights_only=True, map_location=device))
    return model.eval()
