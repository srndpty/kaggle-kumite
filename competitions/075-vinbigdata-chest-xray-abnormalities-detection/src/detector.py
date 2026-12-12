"""Verified Faster R-CNN construction, letterbox geometry and raw output boundaries."""

import io
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import torch
import torch.nn.functional as functional
from metric import Box
from torch import Tensor, nn
from torchvision.models.detection import FasterRCNN, FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.detection._utils import overwrite_eps
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.roi_heads import RoIHeads
from torchvision.models.detection.rpn import RegionProposalNetwork
from torchvision.ops.misc import FrozenBatchNorm2d

from kumite.contracts import PinnedAsset
from kumite.provenance import checked_bytes

WEIGHT = PinnedAsset(
    name="fasterrcnn_coco",
    source_url="https://download.pytorch.org/models/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth",
    revision="torchvision-COCO_V1-258fb6c6",
    files={
        "fasterrcnn_resnet50_fpn_coco-258fb6c6.pth": (
            "258fb6c638b15964ddcdd1ae0748c5eef1be9e732750120cc857feed3faac384"
        ),
    },
    hash_origin="local_observed",
)


@dataclass(frozen=True)
class Letterbox:
    """Continuous original coordinates and exact rounded resize dimensions."""

    width: int
    height: int
    size: int
    flip: bool = False

    @property
    def resized(self) -> tuple[int, int]:
        ratio = self.size / max(self.width, self.height)
        return max(1, round(self.width * ratio)), max(1, round(self.height * ratio))

    def image(self, gray: Tensor) -> Tensor:
        width, height = self.resized
        resized = functional.interpolate(
            gray[None, None], (height, width), mode="bilinear", align_corners=False
        )[0]
        if self.flip:
            resized = resized.flip((-1,))
        return functional.pad(resized, (0, self.size - width, 0, self.size - height)).repeat(
            3, 1, 1
        )

    def project(self, box: Box) -> Box:
        width, height = self.resized
        x0, y0, x1, y1 = box
        if self.flip:
            x0, x1 = self.width - x1, self.width - x0
        return (
            x0 * width / self.width,
            y0 * height / self.height,
            x1 * width / self.width,
            y1 * height / self.height,
        )

    def original(self, boxes: Tensor) -> Tensor:
        width, height = self.resized
        result = boxes.clone()
        result[..., 0::2] = result[..., 0::2].clamp(0, width)
        result[..., 1::2] = result[..., 1::2].clamp(0, height)
        if self.flip:
            result[..., [0, 2]] = width - result[..., [2, 0]]
        result[..., 0::2] *= self.width / width
        result[..., 1::2] *= self.height / height
        result[..., 0::2].clamp_(0, self.width)
        result[..., 1::2].clamp_(0, self.height)
        return result


def require_finite(name: str, values: Sequence[Tensor]) -> None:
    if not values or not all(torch.isfinite(value).all().item() for value in values):
        raise ValueError(f"non-finite raw {name}")


def _rpn_head(_module: nn.Module, _args: object, output: tuple[list[Tensor], list[Tensor]]) -> None:
    objectness, regression = output
    require_finite("RPN objectness or deltas", [*objectness, *regression])


def _roi_head(_module: nn.Module, _args: object, output: tuple[Tensor, Tensor]) -> None:
    require_finite("ROI logits or deltas", output)


def _guard_rpn_decode(model: FasterRCNN) -> None:
    rpn = cast(RegionProposalNetwork, model.rpn)
    coder = rpn.box_coder
    decode = coder.decode

    def checked_decode(deltas: Tensor, anchors: list[Tensor]) -> Tensor:
        decoded = decode(deltas, anchors)
        require_finite("RPN decoded proposals", [decoded])
        return decoded

    vars(coder)["decode"] = checked_decode


def capture_roi_before_nms(model: FasterRCNN) -> None:
    """Replace only the ROI postprocessing stage. Keep RPN proposal filtering and RPN NMS."""
    heads = cast(RoIHeads, model.roi_heads)
    coder = heads.box_coder

    def pre_nms(
        logits: Tensor, deltas: Tensor, proposals: list[Tensor], shapes: list[tuple[int, int]]
    ) -> tuple[list[Tensor], list[Tensor], list[Tensor]]:
        decoded = coder.decode(deltas, proposals)
        require_finite("ROI decoded boxes", [decoded])
        if len(proposals) != len(shapes):
            raise ValueError("ROI proposals do not cover the input batch")
        boxes, scores, labels = [], [], []
        for image_boxes, posterior in zip(
            decoded.split([len(value) for value in proposals], 0),
            logits.softmax(-1).split([len(value) for value in proposals], 0),
            strict=True,
        ):
            foreground = posterior[:, 1:]
            boxes.append(image_boxes[:, 1:].reshape(-1, 4))
            scores.append(foreground.flatten())
            labels.append(
                torch.arange(1, 15, device=posterior.device).expand_as(foreground).flatten()
            )
        return boxes, scores, labels

    vars(heads)["postprocess_detections"] = pre_nms


def model_at(size: int, weight_path: Path, device: torch.device) -> FasterRCNN:
    name, digest = next(iter(WEIGHT.files.items()))
    if weight_path.name != name or FasterRCNN_ResNet50_FPN_Weights.COCO_V1.url != WEIGHT.source_url:
        raise ValueError("COCO pretrained weight identity differs")
    weight_bytes = checked_bytes(weight_path, digest)
    body = resnet_fpn_backbone(
        backbone_name="resnet50", weights=None, norm_layer=FrozenBatchNorm2d, trainable_layers=3
    )
    network = FasterRCNN(body, num_classes=91, min_size=size, max_size=size)
    pretrained = cast(
        dict[str, Tensor],
        torch.load(io.BytesIO(weight_bytes), map_location="cpu", weights_only=True),
    )
    require_finite("COCO weight", list(pretrained.values()))
    network.load_state_dict(pretrained, strict=True)
    overwrite_eps(network, 0.0)
    predictor = network.roi_heads.box_predictor
    if not isinstance(predictor, FastRCNNPredictor):
        raise ValueError("unexpected torchvision box predictor")
    network.roi_heads.box_predictor = FastRCNNPredictor(predictor.cls_score.in_features, 15)
    cast(RegionProposalNetwork, network.rpn).head.register_forward_hook(_rpn_head)
    network.roi_heads.box_predictor.register_forward_hook(_roi_head)
    _guard_rpn_decode(network)
    return network.to(device)
