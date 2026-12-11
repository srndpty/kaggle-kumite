"""オニヒトデ検出器の学習と推論。"""

import hashlib
import io
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from platform import python_version
from zipfile import ZipFile

import torch
import torchvision
from audit import Annotation
from evaluation import Detection, validate_box
from PIL import Image
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms.functional import to_tensor

SEED = 42
STEPS = 2000
WEIGHT_NAME = "fasterrcnn_resnet50_fpn_coco-258fb6c6.pth"
WEIGHT_SHA = "258fb6c638b15964ddcdd1ae0748c5eef1be9e732750120cc857feed3faac384"
DEVICE = torch.device("cuda")


@dataclass(frozen=True)
class Recipe:
    short: int = 640
    long: int = 1136
    balanced: bool = False
    carries: bool = False
    threshold: float = 0.25
    flip: bool = False


RECIPES = {
    "E00": Recipe(),
    "E01": Recipe(short=896, long=1592),
    "E02": Recipe(balanced=True),
    "E03": Recipe(carries=True),
}


def runtime_environment() -> dict[str, object]:
    return {
        "python": python_version(),
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(DEVICE),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cuda_matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        "cpu_threads": torch.get_num_threads(),
    }


def model_state_sha256(model: FasterRCNN) -> str:
    stream = io.BytesIO()
    torch.save(model.state_dict(), stream)
    return hashlib.sha256(stream.getbuffer()).hexdigest()


def check_raw_head(
    _module: torch.nn.Module, _inputs: tuple[torch.Tensor, ...], output: tuple[torch.Tensor, ...]
) -> None:
    if not all(bool(torch.isfinite(value).all()) for value in output):
        raise ValueError("Non-finite value from the box head before postprocessing")


def check_raw_rpn(
    _module: torch.nn.Module,
    _inputs: tuple[object, ...],
    output: tuple[list[torch.Tensor], list[torch.Tensor]],
) -> None:
    for name, tensors in zip(("objectness", "box deltas"), output, strict=True):
        if not all(bool(torch.isfinite(value).all()) for value in tensors):
            raise ValueError(f"Non-finite RPN {name} before proposal filtering")


def install_inference_checks(model: FasterRCNN) -> None:
    model.get_submodule("rpn.head").register_forward_hook(check_raw_rpn)
    model.get_submodule("roi_heads.box_predictor").register_forward_hook(check_raw_head)


def architecture(recipe: Recipe) -> FasterRCNN:
    return FasterRCNN(
        resnet_fpn_backbone(backbone_name="resnet50", weights=None, trainable_layers=3),
        num_classes=91,
        min_size=recipe.short,
        max_size=recipe.long,
        box_score_thresh=0.0,
    )


def build_model(recipe: Recipe, weights: Path) -> FasterRCNN:
    raw = weights.read_bytes()
    if hashlib.sha256(raw).hexdigest() != WEIGHT_SHA:
        raise ValueError("Unexpected SHA-256 for COCO initialization")
    model = architecture(recipe)
    model.load_state_dict(
        torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True), strict=True
    )
    model.roi_heads.box_predictor = FastRCNNPredictor(1024, 2)
    install_inference_checks(model)
    return model.to(DEVICE)


def read_image(archive: ZipFile, row: Annotation) -> torch.Tensor:
    with Image.open(io.BytesIO(archive.read(row.image_path))) as image:
        return to_tensor(image.convert("RGB"))


def fit(archive: ZipFile, rows: Sequence[Annotation], recipe: Recipe, weights: Path) -> FasterRCNN:
    torch.manual_seed(SEED)
    model = build_model(recipe, weights)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.005, momentum=0.9, weight_decay=0.0005)
    rng = random.Random(SEED)
    flip_rng = random.Random(SEED + 1)
    positives = [row for row in rows if row.boxes]
    negatives = [row for row in rows if not row.boxes]
    model.train()
    for step in range(1, STEPS + 1):
        batch = (
            (rng.choice(positives), rng.choice(negatives))
            if recipe.balanced
            else rng.sample(rows, 2)
        )
        images: list[torch.Tensor] = []
        targets: list[dict[str, torch.Tensor]] = []
        for row in batch:
            image = read_image(archive, row)
            boxes = torch.tensor(
                [
                    (x, y, min(x + w, image.shape[-1]), min(y + h, image.shape[-2]))
                    for x, y, w, h in row.boxes
                ],
                dtype=torch.float32,
            ).reshape(-1, 4)
            if recipe.flip and flip_rng.random() < 0.5:
                image = image.flip(-1)
                boxes[:, [0, 2]] = image.shape[-1] - boxes[:, [2, 0]]
            images.append(image.to(DEVICE))
            targets.append(
                {
                    "boxes": boxes.to(DEVICE),
                    "labels": torch.ones(len(boxes), device=DEVICE, dtype=torch.int64),
                }
            )
        optimizer.zero_grad(set_to_none=True)
        losses: dict[str, torch.Tensor] = model(images, targets)
        loss = torch.stack(tuple(losses.values())).sum()
        if not bool(torch.isfinite(loss)):
            raise ValueError("Non-finite training loss")
        loss.backward()
        optimizer.step()
        if step % 250 == 0:
            print(f"updates {step}/{STEPS}, loss={loss.item():.5f}", flush=True)
    return model.eval()


@torch.inference_mode()
def predict(model: FasterRCNN, image: torch.Tensor, threshold: float) -> tuple[Detection, ...]:
    output: dict[str, torch.Tensor] = model([image.to(DEVICE)])[0]
    height, width = image.shape[-2:]
    scores: list[float] = output["scores"].tolist()
    boxes: list[list[float]] = output["boxes"].tolist()
    result = []
    for (x1, y1, x2, y2), score in zip(boxes, scores, strict=True):
        box = (x1, y1, x2 - x1, y2 - y1)
        validate_box(box, width, height)
        if not 0 <= score <= 1:
            raise ValueError(f"Invalid score before thresholding: {score}")
        if score >= threshold:
            result.append(Detection(box, score))
    return tuple(result)
