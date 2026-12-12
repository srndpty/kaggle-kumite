"""Deterministic class-wise filtering of the registered pre-NMS candidates."""

import math
from collections.abc import Sequence

from metric import NO_FINDING, Box, iou, valid_box

type Candidate = tuple[int, float, Box]


def postprocess(
    candidates: Sequence[Candidate], *, width: int, height: int, nms: float
) -> list[Candidate]:
    if width < 1 or height < 1 or nms not in (0.35, 0.5):
        raise ValueError("invalid image or NMS threshold")
    for label, score, box in candidates:
        if (
            type(label) is not int
            or label not in range(14)
            or not math.isfinite(score)
            or not 0 <= score <= 1
            or not valid_box(box)
            or box[2] > width
            or box[3] > height
        ):
            raise ValueError("invalid pre-NMS candidate")
    selected: list[Candidate] = []
    for label in range(14):
        ordered = sorted(
            (
                candidate
                for candidate in candidates
                if candidate[0] == label and candidate[1] >= 0.05
            ),
            key=lambda candidate: (-candidate[1], candidate[2]),
        )[:1000]
        keep: list[Candidate] = []
        for candidate in ordered:
            if all(iou(candidate[2], previous[2]) <= nms for previous in keep):
                keep.append(candidate)
                if len(keep) == 100:
                    break
        selected.extend(keep)
    if selected:
        return sorted(selected, key=lambda candidate: (-candidate[1], candidate[0], candidate[2]))[
            :100
        ]
    maximum = max((score for _, score, _ in candidates), default=0.0)
    return [(14, 1 - maximum, NO_FINDING)]
