"""Great Barrier Reef の矩形検出の評価と時間補完。"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite

Box = tuple[float, float, float, float]  # x, y, width, height
THRESHOLDS = tuple(n / 100 for n in range(30, 81, 5))


@dataclass(frozen=True)
class Detection:
    box: Box
    confidence: float


@dataclass(frozen=True, order=True)
class Frame:
    video: int
    index: int
    sequence: int


def validate_box(box: Box, width: int, height: int) -> None:
    x, y, w, h = box
    if not all(map(isfinite, box)) or not (
        0 <= x < width and 0 <= y < height and 0 < w <= width - x and 0 < h <= height - y
    ):
        raise ValueError(f"Invalid bounding box: {box}")


def validate_label(box: Box, width: int, height: int) -> None:
    x, y, w, h = box
    if not all(map(isfinite, box)) or not (0 <= x < width and 0 <= y < height and w > 0 and h > 0):
        raise ValueError(f"Invalid ground-truth box: {box}")


def iou(first: Box, second: Box) -> float:
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    overlap_w = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    overlap_h = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    intersection = overlap_w * overlap_h
    return intersection / (aw * ah + bw * bh - intersection)


def matched_labels(overlaps: Sequence[Sequence[float]], labels: int, threshold: float) -> set[int]:
    unmatched = set(range(labels))
    for overlap in overlaps:
        match = max(unmatched, key=lambda label: (overlap[label], -label), default=None)
        if match is not None and overlap[match] >= threshold:
            unmatched.remove(match)
    return set(range(labels)) - unmatched


def detection_counts(
    truth: Mapping[str, Sequence[Box]],
    rows: Sequence[tuple[str, Sequence[Detection]]],
    image_sizes: Mapping[str, tuple[int, int]],
) -> tuple[tuple[int, int, int], ...]:
    predictions = dict(rows)
    if len(predictions) != len(rows) or predictions.keys() != truth.keys():
        raise ValueError("Missing, duplicate, or unknown frame ID")
    if image_sizes.keys() != truth.keys():
        raise ValueError("Image sizes do not cover the evaluation frames")
    true_positives = [0] * len(THRESHOLDS)
    label_count = prediction_count = 0
    for frame_id, labels in truth.items():
        width, height = image_sizes[frame_id]
        guesses = sorted(predictions[frame_id], key=lambda item: -item.confidence)
        for box in labels:
            validate_label(box, width, height)
        for guess in guesses:
            validate_box(guess.box, width, height)
            if not isfinite(guess.confidence) or not 0 <= guess.confidence <= 1:
                raise ValueError(f"Invalid confidence: {guess.confidence}")
        label_count += len(labels)
        prediction_count += len(guesses)
        overlaps = [[iou(guess.box, label) for label in labels] for guess in guesses]
        for index, threshold in enumerate(THRESHOLDS):
            true_positives[index] += len(matched_labels(overlaps, len(labels), threshold))
    return tuple((tp, prediction_count - tp, label_count - tp) for tp in true_positives)


def f2_score(counts: Sequence[tuple[int, int, int]]) -> float:
    if len(counts) != len(THRESHOLDS):
        raise ValueError("Expected one count tuple per IoU threshold")
    return sum(5 * tp / max(5 * tp + fp + 4 * fn, 1) for tp, fp, fn in counts) / len(THRESHOLDS)


class PreviousFrame:
    """直前の実検出から未検出の矩形を補う。補完した矩形は次へ持ち越さない。"""

    def __init__(self) -> None:
        self._frame: Frame | None = None
        self._observed: tuple[Detection, ...] = ()

    def update(self, frame: Frame, observed: Sequence[Detection]) -> tuple[Detection, ...]:
        previous = self._frame
        observed = tuple(observed)
        if previous is not None and (frame.video, frame.index) <= (previous.video, previous.index):
            raise ValueError("Frames must arrive in video and frame order")
        consecutive = previous == Frame(frame.video, frame.index - 1, frame.sequence)
        carried = (
            tuple(
                prior
                for prior in self._observed
                if all(iou(prior.box, current.box) < 0.5 for current in observed)
            )
            if consecutive
            else ()
        )
        self._frame = frame
        self._observed = observed
        return observed + carried
