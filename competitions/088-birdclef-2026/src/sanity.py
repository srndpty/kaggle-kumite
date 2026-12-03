"""少数の短い録音でモデルの適合と出力順を確認する。"""

from collections.abc import Callable

import numpy as np
import torch
from dataset import SEED, WINDOW, Dataset, crop
from model import build, finite
from numpy.typing import NDArray


def overfit(
    data: Dataset,
    predictor: Callable[[torch.nn.Module, NDArray[np.float32], torch.device], NDArray[np.float32]],
) -> dict[str, object]:
    chosen: list[int] = []
    seen: set[str] = set()
    for index, label in enumerate(data.focal_labels):
        if label not in seen:
            chosen.append(index)
            seen.add(label)
        if len(chosen) == 5:
            break
    windows = []
    for i in chosen:
        wave = data.read(data.focal[i])
        windows.append(crop(wave, max(0, (len(wave) - WINDOW) // 2)))
    inputs = np.stack(windows)
    targets = data.focal_targets[chosen]
    torch.manual_seed(SEED)
    net = build(len(data.species))
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.01)
    criterion = torch.nn.BCEWithLogitsLoss()
    x = torch.from_numpy(inputs)
    y = torch.from_numpy(targets)
    losses = []
    for _ in range(100):
        optimizer.zero_grad(set_to_none=True)
        loss = finite(criterion(finite(net(x), "sanity logits"), y), "sanity loss")
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    scores = predictor(net.eval(), inputs, torch.device("cpu"))
    top = np.argsort(-scores, axis=1, kind="stable")
    labels = targets.argmax(axis=1)
    return {
        "recordings": len(inputs),
        "first_loss": losses[0],
        "last_loss": losses[-1],
        "top1": int((top[:, 0] == labels).sum()),
        "top5": int((top[:, :5] == labels[:, None]).any(axis=1).sum()),
    }
