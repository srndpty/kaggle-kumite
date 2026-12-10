"""Kaggle とローカルで共有する提出 CSV の生成と検査。"""

import csv
import math
from pathlib import Path

import torch
from metric import decode_bitmap, encode_bitmap
from tiles import SIZE
from torchvision.models.detection import MaskRCNN
from vessel_model import DEVICE, InferenceCounts, Recipe, make_model, predict

COLUMNS = ["id", "height", "width", "prediction_string"]


def test_images(data: Path) -> list[Path]:
    images = sorted((data / "test").glob("*.tif"))
    if not images or len({image.stem for image in images}) != len(images):
        raise ValueError("テスト画像の ID が空または重複しています")
    return images


def load_checkpoint(path: Path, recipe: Recipe) -> MaskRCNN:
    model = make_model(recipe)
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"), strict=True)
    return model.to(DEVICE).eval()


def write_submission(
    model: MaskRCNN, images: list[Path], output: Path, counts: InferenceCounts | None = None
) -> None:
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(COLUMNS)
        for image in images:
            detections = predict(model, image, counts)
            writer.writerow(
                [
                    image.stem,
                    SIZE,
                    SIZE,
                    " ".join(
                        f"0 {entry.confidence:.9g} {encode_bitmap(entry.mask)}"
                        for entry in detections
                    ),
                ]
            )


def validate_submission(path: Path, images: list[Path]) -> None:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != COLUMNS:
            raise ValueError("提出 CSV の列が不正です")
        for row, image in zip(reader, images, strict=True):
            if None in row or (row["id"], row["height"], row["width"]) != (
                image.stem,
                str(SIZE),
                str(SIZE),
            ):
                raise ValueError("提出 CSV の ID または寸法が不正です")
            tokens = row["prediction_string"].split()
            for label, confidence, bitmap in zip(
                tokens[::3], tokens[1::3], tokens[2::3], strict=True
            ):
                value = float(confidence)
                if label != "0" or not math.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError("提出 CSV のラベルまたは信頼度が不正です")
                decode_bitmap(bitmap, (SIZE, SIZE))
