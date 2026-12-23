"""テスト用の合成データ。個体ごとに色と縞の決まった画像を、位置と明るさを変えて作る。"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import timm
from data import write_manifest
from PIL import Image
from safetensors.torch import save_file

from kumite.provenance import file_sha256

BACKBONE = "test_resnet.r160_in1k"
IMAGES_PER_ID = (1, 1, 2, 3, 8, 8, 8, 8, 8)
N_NEW = 40


def _picture(rng: np.random.Generator, look: np.random.Generator) -> Image.Image:
    """look が模様（個体）を、rng が撮り方（1 枚ごとの違い）を決める。"""
    color = look.integers(30, 226, 3)
    period, tilt = look.integers(6, 30), look.uniform(-1, 1)
    y, x = np.mgrid[0:48, 0:96]
    wave = np.sin((x + tilt * y + rng.uniform(0, 4)) * 2 * np.pi / period)
    pixels = color + 60 * wave[..., None] + rng.normal(0, 12, (48, 96, 3)) + rng.uniform(-15, 15)
    return Image.fromarray(pixels.clip(0, 255).astype(np.uint8))


def write_competition(root: Path) -> None:
    """data/ と source_files.json を、本物と同じ形で作る。"""
    data = root / "data"
    rng = np.random.default_rng(0)
    for part in ("train", "test", "weights"):
        (data / part).mkdir(parents=True)
    looks = [f"w_{i:07x}" for i, n in enumerate(IMAGES_PER_ID) for _ in range(n)]
    rows = [(name, int(name[2:], 16)) for name in looks]
    rows += [("new_whale", 1000 + i) for i in range(N_NEW)]
    with (data / "train.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("Image", "Id"))
        for i, p in enumerate(rng.permutation(len(rows)).tolist()):
            name, look = rows[p]
            _picture(rng, np.random.default_rng(look)).save(data / "train" / f"{i:04d}.jpg")
            writer.writerow((f"{i:04d}.jpg", name))
    with (data / "sample_submission.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("Image", "Id"))
        for i in range(12):
            _picture(rng, np.random.default_rng(i)).save(data / "test" / f"t{i:03d}.jpg")
            writer.writerow((f"t{i:03d}.jpg", "new_whale w_0000000"))
    write_manifest(root)


def write_weights(root: Path) -> str:
    """乱数で初期化した重みを、配布ファイルと同じ形（分類層つき）で書き、SHA-256 を返す。"""
    path = root / "data" / "weights" / f"{BACKBONE}.safetensors"
    model = timm.create_model(BACKBONE, pretrained=False, num_classes=3)
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, path)
    return file_sha256(path)
