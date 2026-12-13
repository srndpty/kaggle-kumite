"""Kaggle とローカルの提出 CSV 生成に使う推論入口。"""

import csv
from pathlib import Path

import numpy as np
import torch
from ink import encode_prediction
from ink_model import Recipe, infer, network
from PIL import Image


def restored(path: Path, recipe: Recipe, device: str) -> torch.nn.Module:
    model = network(recipe).to(device)
    model.load_state_dict(torch.load(path, weights_only=True, map_location=device), strict=True)
    return model.eval()


def predict_submission(
    model: torch.nn.Module, data: Path, output: Path, recipe: Recipe, device: str = "cuda"
) -> None:
    with (data / "sample_submission.csv").open(newline="", encoding="utf-8") as stream:
        ids = [row["Id"] for row in csv.DictReader(stream)]
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("Id", "Predicted"))
        for fragment in ids:
            base = data / "test" / fragment
            with Image.open(base / "mask.png") as image:
                valid = np.asarray(image) != 0
            volume = np.empty((recipe.depth, *valid.shape), dtype=np.uint16)
            for channel, index in enumerate(range(32 - recipe.depth // 2, 33 + recipe.depth // 2)):
                with Image.open(base / "surface_volume" / f"{index:02d}.tif") as image:
                    raw = np.asarray(image)
                    if raw.shape != valid.shape or raw.dtype.kind != "u" or raw.dtype.itemsize != 2:
                        raise ValueError(f"提出用 TIFF 不正: {fragment}/{index}")
                    volume[channel] = raw
            probability = infer(model, volume, valid, recipe, device)
            writer.writerow((fragment, encode_prediction(probability, valid)))
