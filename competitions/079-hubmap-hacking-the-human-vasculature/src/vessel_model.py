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
    quarter_turn: bool = False


RECIPES = {
    "E00": Recipe(),
    "E01": Recipe(size=512),
    "E02": Recipe(include_dataset2=True),
    "E03": Recipe(horizontal_flip=True),
}


def check_raw_head(
    _module: torch.nn.Module,
    _inputs: tuple[torch.Tensor, ...],
    outputs: torch.Tensor | tuple[torch.Tensor, ...],
) -> None:
    tensors = (outputs,) if isinstance(outputs, torch.Tensor) else outputs
    if not all(bool(torch.isfinite(tensor).all()) for tensor in tensors):
        raise ValueError("候補の選別前に非有限のモデル出力を検出しました")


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
    model.roi_heads.box_predictor.register_forward_hook(check_raw_head)
    model.roi_heads.mask_predictor.register_forward_hook(check_raw_head)
    return model


def read_image(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        if image.size != (SIZE, SIZE):
            raise ValueError(f"タイルの寸法が不正です: {path}")
        rgb = np.asarray(image.convert("RGB")).copy()
    return torch.from_numpy(rgb).permute(2, 0, 1).to(dtype=torch.float32) / 255


def sample(
    path: Path, tile: Tile, *, flip: bool, turns: int = 0
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    image = read_image(path)
    masks = [mask[:, ::-1] if flip else mask for mask in rasterize(tile)]
    if flip:
        image = image.flip(-1)
    if turns:
        image = torch.rot90(image, turns, (-2, -1))
        masks = [np.rot90(mask, turns) for mask in masks]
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


@dataclass(frozen=True)
class TrainingCounts:
    optimizer_steps: int
    unique_seen_tiles: int
    sample_draws: int


BATCH_SIZE = 2


def train(
    model: MaskRCNN, data: Path, tiles: list[Tile], recipe: Recipe, *, steps: int
) -> TrainingCounts:
    if not tiles or steps <= 0:
        raise ValueError("学習対象と正の更新回数が必要です")
    model.to(DEVICE).train()
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.eval()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0025, momentum=0.9, weight_decay=0.0005)
    rng = random.Random(SEED)
    rotation_rng = random.Random(SEED + 1)
    order: list[Tile] = []
    seen: set[str] = set()
    draws = 0
    for step in range(steps):
        images = []
        targets = []
        for _ in range(BATCH_SIZE):
            if not order:
                order = rng.sample(tiles, len(tiles))
            tile = order.pop()
            flip_draw = rng.random() < 0.5
            image, target = sample(
                data / "train" / f"{tile.id}.tif",
                tile,
                flip=recipe.horizontal_flip and flip_draw,
                turns=rotation_rng.randrange(4) if recipe.quarter_turn else 0,
            )
            images.append(image.to(DEVICE))
            targets.append({key: value.to(DEVICE) for key, value in target.items()})
            seen.add(tile.id)
            draws += 1
        optimizer.zero_grad(set_to_none=True)
        values = model(images, targets)
        loss = torch.stack(list(values.values())).sum()
        if not bool(torch.isfinite(loss)):
            raise ValueError(f"非有限の学習損失: {step}")
        loss.backward()
        optimizer.step()
        if (step + 1) % 50 == 0:
            print(f"step {step + 1}/{steps}: {loss.item():.5f}", flush=True)
    model.eval()
    return TrainingCounts(steps, len(seen), draws)


@dataclass
class InferenceCounts:
    box_head_checks: int = 0
    mask_head_checks: int = 0
    raw_tensors: int = 0
    validated_tiles: int = 0
    empty_tiles: int = 0
    excluded_empty_masks: int = 0
    excluded_class: int = 0
    foreground_scores_at_or_below_threshold: int = 0


@torch.inference_mode()
def predict(model: MaskRCNN, path: Path, counts: InferenceCounts | None = None) -> list[Detection]:
    def count_box(_module: object, _inputs: object, outputs: tuple[torch.Tensor, ...]) -> None:
        assert counts is not None
        counts.box_head_checks += 1
        counts.raw_tensors += len(outputs)
        probabilities = outputs[0].softmax(dim=-1)
        threshold = model.roi_heads.score_thresh
        if not isinstance(threshold, (int, float)):
            raise ValueError("ROI の信頼度閾値が数値ではありません")
        counts.foreground_scores_at_or_below_threshold += int(
            (probabilities[:, 1] <= threshold).sum().item()
        )

    def count_mask(_module: object, _inputs: object, _outputs: torch.Tensor) -> None:
        assert counts is not None
        counts.mask_head_checks += 1
        counts.raw_tensors += 1

    handles = []
    if counts is not None:
        box_head = model.roi_heads.box_predictor
        mask_head = model.roi_heads.mask_predictor
        assert isinstance(box_head, torch.nn.Module) and isinstance(mask_head, torch.nn.Module)
        handles = [
            box_head.register_forward_hook(count_box),
            mask_head.register_forward_hook(count_mask),
        ]
    try:
        (output,) = model([read_image(path).to(DEVICE)])
    finally:
        for handle in handles:
            handle.remove()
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
        elif counts is not None:
            if label == 1:
                counts.excluded_empty_masks += 1
            else:
                counts.excluded_class += 1
    if counts is not None:
        counts.validated_tiles += 1
        counts.empty_tiles += int(not result)
    return result
