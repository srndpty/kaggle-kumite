"""固定長学習と同一初期化・行順の監査。"""

import os
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from design import CFG
from features import fit_scaling, transform
from inputs import Images
from torch import nn

from kumite.provenance import array_sha256

Augment = Callable[[torch.Tensor, int, int], torch.Tensor]


class CNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        width = 3
        for out in CFG["architecture"]["conv_widths"]:
            layers.extend(
                [
                    nn.Conv2d(width, out, 3, padding=1, bias=False),
                    nn.BatchNorm2d(out),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                ]
            )
            width = out
        self.encoder = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Linear(width + 1, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x).mean((2, 3))
        return self.head(torch.cat((z, angle), 1)).flatten()


def setup() -> None:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA が必要")


def fit_predict(
    train: Images,
    target: Images,
    tr: np.ndarray,
    va: np.ndarray,
    cfg: dict[str, Any],
    augment: Augment | None = None,
    *,
    device: str = "cuda",
) -> tuple[np.ndarray, dict[str, Any]]:
    assert train.labels is not None
    scale = fit_scaling(train, tr)
    recipe = cfg["recipe"]
    x, a = transform(train, tr, scale, recipe)
    vx, va_angle = transform(target, va, scale, recipe)
    flags = CFG["recipes"][recipe]
    for image, angle in [(x, a), (vx, va_angle)]:
        if image.shape[1:] != (3, 75, 75) or angle.shape != (len(image), 1):
            raise ValueError("入力幅")
        if (
            (not flags["image"] and image.any())
            or (not flags["difference"] and image[:, 2].any())
            or (not flags["angle"] and angle.any())
        ):
            raise ValueError("マスク不一致")
    seed = cfg["seed"]
    torch.manual_seed(seed)
    model = CNN()
    initial = nn.utils.parameters_to_vector(model.parameters()).detach().numpy()
    p = CFG["training"]
    rng = np.random.default_rng(seed)
    order = np.stack([rng.permutation(len(tr)) for _ in range(p["epochs"])])
    stats = dict(
        initial=array_sha256(initial),
        parameters=int(initial.size),
        order=array_sha256(tr[order]),
        width=[3, 1],
        train=array_sha256(tr),
        scaling=[
            *scale.mean.ravel().tolist(),
            *scale.std.ravel().tolist(),
            scale.median_angle,
            scale.mean_angle,
            scale.std_angle,
        ],
    )
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    loss = nn.BCEWithLogitsLoss()
    images, aux, y = [
        torch.as_tensor(v, device=device, dtype=torch.float32) for v in (x, a, train.labels[tr])
    ]
    ok = torch.tensor(True, device=device)
    for epoch, indices in enumerate(torch.as_tensor(order, device=device)):
        current = images if augment is None else augment(images, epoch, seed)
        for batch in indices.split(p["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            logits = model(current[batch], aux[batch])
            ok.logical_and_(torch.isfinite(logits.detach()).all())
            loss(logits, y[batch]).backward()
            optimizer.step()
    if not ok.item():
        raise ValueError("学習 logits が非有限")
    model.eval()
    with torch.no_grad():
        raw = (
            torch.cat(
                [
                    model(
                        torch.as_tensor(vx[i : i + 128], device=device),
                        torch.as_tensor(va_angle[i : i + 128], device=device),
                    )
                    for i in range(0, len(va), 128)
                ]
            )
            .cpu()
            .numpy()
            .astype(np.float64)
        )
    if not np.isfinite(raw).all():
        raise ValueError("推論 logits が非有限")
    return raw, stats
