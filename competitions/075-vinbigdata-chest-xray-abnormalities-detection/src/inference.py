"""Turn ROI outputs from the same source into reusable original-space candidates."""

from collections.abc import Sequence

import torch
from detector import Letterbox, require_finite
from postprocess import Candidate
from torch import Tensor
from torchvision.models.detection import FasterRCNN


def extract_candidates(output: dict[str, Tensor], geometry: Letterbox) -> list[Candidate]:
    require_finite("ROI candidates before clipping", list(output.values()))
    scores, labels = output["scores"], output["labels"]
    if not (
        scores.ndim == 1
        and labels.shape == scores.shape
        and output["boxes"].shape == (len(scores), 4)
        and labels.dtype == torch.int64
        and ((labels >= 1) & (labels <= 14)).all().item()
        and ((scores >= 0) & (scores <= 1)).all().item()
    ):
        raise ValueError("invalid ROI candidate schema")
    boxes = geometry.original(output["boxes"])
    nonempty = ((boxes[:, 2:4] - boxes[:, :2]) > 0).all(dim=1)
    retained = nonempty & (scores >= 0.05)
    if not retained.any().item() and nonempty.any().item():
        retained[scores.masked_fill(~nonempty, -1).argmax()] = True
    return [
        (int(label) - 1, float(score), (float(x0), float(y0), float(x1), float(y1)))
        for label, score, (x0, y0, x1, y1) in zip(
            labels[retained].tolist(),
            scores[retained].tolist(),
            boxes[retained].tolist(),
            strict=True,
        )
    ]


def candidate_batch(
    model: FasterRCNN, images: list[Tensor], geometries: Sequence[Letterbox], *, tta: bool
) -> list[list[Candidate]]:
    if len(images) != len(geometries):
        raise ValueError("geometry does not match model input")
    with torch.inference_mode():
        rows = [
            extract_candidates(output, geometry)
            for output, geometry in zip(model(images), geometries, strict=True)
        ]
        if tta:
            mirrored = []
            for image, geometry in zip(images, geometries, strict=True):
                if geometry.flip:
                    raise ValueError("TTA input must use the canonical orientation")
                width, _ = geometry.resized
                flipped = image.clone()
                flipped[..., :width] = image[..., :width].flip((-1,))
                mirrored.append(flipped)
            for output, geometry, row in zip(model(mirrored), geometries, rows, strict=True):
                row.extend(
                    extract_candidates(
                        output, Letterbox(geometry.width, geometry.height, geometry.size, True)
                    )
                )
    return rows
