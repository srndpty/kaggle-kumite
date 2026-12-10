"""Mask R-CNN の学習と元解像度での推論。"""

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from metric import Detection
from PIL import Image
from tiles import SIZE, Tile, rasterize
from torchvision.models.detection import MaskRCNN, maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

SEED = 42
STEPS = 300
DEVICE = torch.device("cuda")
WEIGHTS_NAME = "maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth"


@dataclass(frozen=True)
class Recipe:
    size: int = 384
    include_dataset2: bool = False
    horizontal_flip: bool = False


RECIPES = {
    "E00": Recipe(),
    "E01": Recipe(size=512),
    "E02": Recipe(include_dataset2=True),
    "E03": Recipe(horizontal_flip=True),
}


def make_model(recipe: Recipe, *, pretrained: Path | None = None) -> MaskRCNN:
    model = maskrcnn_resnet50_fpn(
        weights=None,
        weights_backbone=None,
        min_size=recipe.size,
        max_size=recipe.size,
        box_score_thresh=0.01,
        box_detections_per_img=100,
    )
    if pretrained is not None:
        state = torch.load(pretrained, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
    model.roi_heads.box_predictor = FastRCNNPredictor(1024, 2)
    model.roi_heads.mask_predictor = MaskRCNNPredictor(256, 256, 2)
    return model


def read_image(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        if image.size != (SIZE, SIZE):
            raise ValueError(f"タイルの寸法が不正です: {path}")
        rgb = np.asarray(image.convert("RGB")).copy()
    return torch.from_numpy(rgb).permute(2, 0, 1).to(dtype=torch.float32) / 255


def sample(path: Path, tile: Tile, *, flip: bool) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    image = read_image(path)
    masks = [mask[:, ::-1] if flip else mask for mask in rasterize(tile)]
    if flip:
        image = image.flip(-1)
    boxes = []
    for mask in masks:
        y, x = np.where(mask)
        boxes.append([x.min(), y.min(), x.max() + 1, y.max() + 1])
    target = {
        "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
        "labels": torch.ones(len(boxes), dtype=torch.int64),
        "masks": torch.from_numpy(np.asarray(masks, dtype=np.uint8).reshape(-1, SIZE, SIZE)),
    }
    return image, target


def train(model: MaskRCNN, data: Path, tiles: list[Tile], recipe: Recipe) -> MaskRCNN:
    model.to(DEVICE).train()
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.eval()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0025, momentum=0.9, weight_decay=0.0005)
    rng = random.Random(SEED)
    order: list[Tile] = []
    for step in range(STEPS):
        images = []
        targets = []
        for _ in range(2):
            if not order:
                order = rng.sample(tiles, len(tiles))
            tile = order.pop()
            flip_draw = rng.random() < 0.5
            image, target = sample(
                data / "train" / f"{tile.id}.tif", tile, flip=recipe.horizontal_flip and flip_draw
            )
            images.append(image.to(DEVICE))
            targets.append({key: value.to(DEVICE) for key, value in target.items()})
        optimizer.zero_grad(set_to_none=True)
        values = model(images, targets)
        loss = torch.stack(list(values.values())).sum()
        if not bool(torch.isfinite(loss)):
            raise ValueError(f"非有限の学習損失: {step}")
        loss.backward()
        optimizer.step()
        if (step + 1) % 50 == 0:
            print(f"step {step + 1}/{STEPS}: {loss.item():.5f}", flush=True)
    return model.eval()


@torch.inference_mode()
def predict(model: MaskRCNN, path: Path) -> list[Detection]:
    (output,) = model([read_image(path).to(DEVICE)])
    labels = output["labels"].cpu().numpy()
    scores = output["scores"].cpu().numpy()
    masks = output["masks"].cpu().numpy()
    if (
        masks.shape != (len(scores), 1, SIZE, SIZE)
        or labels.shape != scores.shape
        or not np.isfinite(masks).all()
        or not np.isfinite(scores).all()
        or np.any((masks < 0) | (masks > 1))
        or np.any((scores < 0) | (scores > 1))
    ):
        raise ValueError(f"後処理前のモデル出力が不正です: {path.name}")
    result = []
    for label, confidence, probability in zip(labels, scores, masks[:, 0], strict=True):
        mask = probability >= 0.5
        if label == 1 and mask.any():
            result.append(Detection(float(confidence), mask))
    return result
