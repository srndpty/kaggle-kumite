"""CPU/CUDA での矩形検出と共通の候補後処理。"""

from pathlib import Path

import numpy as np
import torch
from prepare import CACHE_SIDE, SEED, box_scale, size_for
from torch import Tensor
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn
from torchvision.models.detection.faster_rcnn import FasterRCNN, FastRCNNPredictor
from torchvision.ops import nms

from kumite.provenance import array_sha256, file_sha256

MAX_BOXES = 100
EPOCHS = 8
BATCH = 4
LR = 0.001
WEIGHT_DECAY = 0.0001
MOMENTUM = 0.9
GRAD_NORM = 5.0


def create_model(size: int, weights: Path | None = None) -> FasterRCNN:
    model = fasterrcnn_mobilenet_v3_large_320_fpn(
        weights=None,
        weights_backbone=None,
        min_size=size,
        max_size=size,
        box_score_thresh=0.01,
        box_nms_thresh=1.0,
        box_detections_per_img=MAX_BOXES,
    )
    if weights is not None:
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    predictor = model.roi_heads.box_predictor
    if not isinstance(predictor, FastRCNNPredictor):
        raise TypeError("Unexpected torchvision box predictor")
    model.roi_heads.box_predictor = FastRCNNPredictor(predictor.cls_score.in_features, 2)
    return model


def flip_boxes(boxes: np.ndarray, width: int) -> np.ndarray:
    flipped = boxes.copy()
    flipped[:, [0, 2]] = width - boxes[:, [2, 0]]
    return flipped


def pack(boxes: np.ndarray, confidence: np.ndarray) -> np.ndarray:
    if len(boxes) > MAX_BOXES:
        raise ValueError("Too many candidates for padded OOF")
    result = np.zeros((MAX_BOXES, 5), dtype=np.float32)
    result[: len(boxes), :4] = boxes
    result[: len(boxes), 4] = confidence
    return result


def detections(values: np.ndarray) -> np.ndarray:
    if values.ndim != 2 or values.shape[1] != 5 or not np.isfinite(values).all():
        raise ValueError("Invalid detection array")
    conf = values[:, 4]
    boxes = values[conf > 0]
    if (
        (conf < 0).any()
        or (conf > 1).any()
        or (values[conf == 0, :4] != 0).any()
        or (boxes[:, :4] < 0).any()
        or (boxes[:, 2:4] <= boxes[:, :2]).any()
    ):
        raise ValueError("Invalid detection coordinates or confidence")
    return boxes


def postprocess(values: np.ndarray, threshold: float, overlap: float) -> np.ndarray:
    rows = detections(values)
    rows = rows[rows[:, 4] >= threshold]
    indices = nms(torch.from_numpy(rows[:, :4]), torch.from_numpy(rows[:, 4]), overlap)
    kept = rows[indices.numpy()[:MAX_BOXES]]
    return pack(kept[:, :4], kept[:, 4])


def batch_images(
    pixels: np.ndarray,
    records: list[dict],
    rows: np.ndarray,
    side: int,
    device: torch.device,
    *,
    flip: bool = False,
    include_targets: bool = False,
) -> tuple[list[Tensor], list[dict[str, Tensor]]]:
    data = torch.as_tensor(pixels[rows], device=device).unsqueeze(1).float() / 255
    images, targets = [], []
    for pixel, i in zip(data, rows, strict=True):
        row = records[int(i)]
        width, height = row["width"], row["height"]
        cache_w, cache_h = size_for(width, height, CACHE_SIDE)
        w, h = size_for(width, height, side)
        image = pixel[:, :cache_h, :cache_w].unsqueeze(0)
        if (w, h) != (cache_w, cache_h):
            image = torch.nn.functional.interpolate(
                image, size=(h, w), mode="bilinear", align_corners=False, antialias=True
            )
        image = image.squeeze(0).expand(3, -1, -1)
        images.append(image.flip(-1) if flip else image)
        if not include_targets:
            continue
        boxes = box_scale(np.asarray(row["boxes"]).reshape(-1, 4), width, height, side)
        targets.append(
            {
                "boxes": torch.from_numpy(boxes).to(device),
                "labels": torch.ones(len(boxes), dtype=torch.int64, device=device),
            }
        )
    return images, targets


def validate_prediction_batch(
    values: np.ndarray, count: int, *, dtype: type[np.float32] | type[np.float64] = np.float32
) -> None:
    if values.shape != (count, MAX_BOXES, 5):
        raise ValueError("Invalid prediction batch shape")
    if values.dtype != dtype:
        raise ValueError("Invalid prediction batch dtype")


def validate_checkpoint(saved: dict, contract: dict, epochs: int) -> int:
    epoch = saved.get("epoch")
    if type(epoch) is not int or not 0 <= epoch <= epochs:
        raise ValueError("Invalid checkpoint epoch")
    if saved.get("contract") != contract:
        raise ValueError("Checkpoint training contract differs")
    return epoch


def fit(
    pixels: np.ndarray,
    records: list[dict],
    rows: np.ndarray,
    size: int,
    weights: Path | None,
    device: torch.device,
    *,
    epochs: int = EPOCHS,
    checkpoint: Path | None = None,
    checkpoint_context: str | None = None,
) -> FasterRCNN:
    torch.manual_seed(SEED)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        device = torch.empty(0, device=device).device
    contract = {
        "rows": array_sha256(rows),
        "context": checkpoint_context,
        "size": size,
        "epochs": epochs,
        "device": str(device),
        "precision": torch.get_float32_matmul_precision(),
        "weights": file_sha256(weights) if weights is not None else None,
        "seed": SEED,
        "batch": BATCH,
        "lr": LR,
        "momentum": MOMENTUM,
        "weight_decay": WEIGHT_DECAY,
        "grad_norm": GRAD_NORM,
    }
    generator = np.random.default_rng(SEED)
    model = create_model(size, weights).to(device)
    # COCO による特徴抽出器を固定して、各 fold で検出ヘッドだけを適合する。
    model.backbone.requires_grad_(False)
    optimizer = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad],
        lr=LR,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY,
    )
    start_epoch = 0
    if checkpoint is not None and checkpoint.is_file():
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        start_epoch = validate_checkpoint(saved, contract, epochs)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"].cpu(), device)
        for _ in range(start_epoch):
            generator.permutation(rows)
    for epoch in range(start_epoch, epochs):
        model.train()
        model.backbone.eval()
        order = generator.permutation(rows)
        total = torch.zeros((), device=device)
        for start in range(0, len(order), BATCH):
            images, targets = batch_images(
                pixels, records, order[start : start + BATCH], size, device, include_targets=True
            )
            optimizer.zero_grad(set_to_none=True)
            losses = model(images, targets)
            loss = sum(losses.values())
            if not isinstance(loss, Tensor):
                raise ValueError("Detector did not return training losses")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_NORM)
            optimizer.step()
            total += loss.detach()
        if not torch.isfinite(total):
            raise ValueError("Nonfinite training loss")
        print(
            f"epoch {epoch + 1}/{epochs} loss={total.item() / ((len(order) + BATCH - 1) // BATCH):.5f}",
            flush=True,
        )
        if checkpoint is not None:
            next_file = checkpoint.with_suffix(".tmp")
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                    "epoch": epoch + 1,
                    "contract": contract,
                },
                next_file,
            )
            next_file.replace(checkpoint)
    return model


@torch.inference_mode()
def predict(
    model: FasterRCNN,
    pixels: np.ndarray,
    records: list[dict],
    rows: np.ndarray,
    side: int,
    device: torch.device,
    *,
    flip: bool = False,
) -> np.ndarray:
    model.eval()
    result = []
    for start in range(0, len(rows), BATCH):
        subset = rows[start : start + BATCH]
        images, _ = batch_images(pixels, records, subset, side, device, flip=flip)
        for i, prediction in zip(subset, model(images), strict=True):
            row = records[int(i)]
            width, height = row["width"], row["height"]
            w, h = size_for(width, height, side)
            boxes = prediction["boxes"].cpu().numpy()
            scores = prediction["scores"].cpu().numpy()
            if scores.ndim != 1 or boxes.shape != (len(scores), 4):
                raise ValueError("Invalid model output shape")
            if not np.isfinite(boxes).all():
                raise ValueError("Nonfinite predicted coordinates")
            if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
                raise ValueError("Invalid confidence scores")
            if flip:
                boxes = flip_boxes(boxes, w)
            boxes *= [width / w, height / h, width / w, height / h]
            boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, width)
            boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, height)
            valid = (boxes[:, 2:] > boxes[:, :2]).all(axis=1)
            result.append(pack(boxes[valid], scores[valid]))
    values = np.stack(result) if result else np.zeros((0, MAX_BOXES, 5), dtype=np.float32)
    validate_prediction_batch(values, len(rows))
    return values
