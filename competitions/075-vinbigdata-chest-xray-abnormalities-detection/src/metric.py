"""Fixed local VOC-style proxy metric and reader-aware ground truth."""

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from itertools import combinations
from statistics import mean

type Box = tuple[float, float, float, float]
type Detection = tuple[str, float, Box]
type Finding = tuple[str, Box]
type Truth = dict[int, dict[str, list[Box]]]

CLASSES = range(15)
NO_FINDING = (0.0, 0.0, 1.0, 1.0)
AP_IOU = 0.4
READER_IOU = 0.5


def valid_box(box: Box) -> bool:
    x0, y0, x1, y1 = box
    return all(map(math.isfinite, box)) and 0 <= x0 < x1 and 0 <= y0 < y1


def iou(a: Box, b: Box) -> float:
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    return intersection / (
        (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    )


def average_precision(detections: Sequence[Detection], truth: Mapping[str, Sequence[Box]]) -> float:
    size = sum(map(len, truth.values()))
    if not size:
        raise ValueError("class has no ground truth")
    used: set[tuple[str, int]] = set()
    precision: list[float] = []
    hits: list[bool] = []
    for image, confidence, box in detections:
        if (
            not image
            or not math.isfinite(confidence)
            or not 0 <= confidence <= 1
            or not valid_box(box)
        ):
            raise ValueError("invalid detection")
    order = sorted(detections, key=lambda entry: (-entry[1], entry[0], entry[2]))
    for rank, (image, _, box) in enumerate(order, start=1):
        candidates = truth.get(image, ())
        overlaps = [iou(box, candidate) for candidate in candidates]
        best = max(range(len(overlaps)), key=overlaps.__getitem__, default=-1)
        hit = best >= 0 and overlaps[best] > AP_IOU and (image, best) not in used
        if hit:
            used.add((image, best))
        hits.append(hit)
        precision.append(len(used) / rank)
    envelope = 0.0
    area = 0.0
    for hit, value in reversed(list(zip(hits, precision, strict=True))):
        envelope = max(envelope, value)
        if hit:
            area += envelope / size
    return area


def reader_findings(
    annotations: Iterable[Mapping[str, str]],
) -> dict[str, dict[int, set[Finding]]]:
    images: dict[str, dict[int, set[Finding]]] = defaultdict(lambda: defaultdict(set))
    for row in annotations:
        image_id, reader, label = row["image_id"], row["rad_id"], int(row["class_id"])
        if not image_id or not reader or label not in CLASSES:
            raise ValueError("invalid annotation identity or class")
        image = images[image_id]
        if label != 14:
            box = tuple(float(row[column]) for column in ("x_min", "y_min", "x_max", "y_max"))
            x0, y0, x1, y1 = box
            bounds = (x0, y0, x1, y1)
            if not valid_box(bounds):
                raise ValueError("invalid annotation box")
            image[label].add((reader, bounds))
    return images


def cross_reader_ious(findings: set[Finding]) -> list[float]:
    return [iou(a, b) for (ra, a), (rb, b) in combinations(sorted(findings), 2) if ra != rb]


def merge_readers(findings: set[Finding]) -> list[Box]:
    """Greedy complete linkage with one box per reader and equal reader weight."""
    clusters = [(finding,) for finding in sorted(findings)]
    while True:
        pairs = []
        for i, j in combinations(range(len(clusters)), 2):
            a, b = clusters[i], clusters[j]
            if {reader for reader, _ in a} & {reader for reader, _ in b}:
                continue
            overlap = min(iou(left, right) for _, left in a for _, right in b)
            if overlap >= READER_IOU:
                pairs.append((-overlap, a, b, i, j))
        if not pairs:
            break
        _, a, b, i, j = min(pairs)
        clusters[i] = tuple(sorted(a + b))
        del clusters[j]
    result: list[Box] = []
    for cluster in clusters:
        x0, y0, x1, y1 = (mean(coords) for coords in zip(*(box for _, box in cluster), strict=True))
        result.append((x0, y0, x1, y1))
    return sorted(result)


def annotation_truth(annotations: Iterable[Mapping[str, str]], *, exact: bool = False) -> Truth:
    result: Truth = {label: {} for label in CLASSES}
    for image_id, findings in reader_findings(annotations).items():
        if not findings:
            result[14][image_id] = [NO_FINDING]
        for label, boxes in findings.items():
            result[label][image_id] = (
                sorted({box for _, box in boxes}) if exact else merge_readers(boxes)
            )
    return result


def mean_average_precision(
    detections: Mapping[int, Sequence[Detection]],
    truth: Truth,
    *,
    dimensions: Mapping[str, tuple[int, int]],
) -> float:
    if any(type(label) is not int or label not in CLASSES for label in detections) or set(
        truth
    ) != set(CLASSES):
        raise ValueError("invalid scoring class")
    population = {image_id for by_image in truth.values() for image_id in by_image}
    if set(dimensions) != population or any(min(size) < 1 for size in dimensions.values()):
        raise ValueError("dimensions differ from the scoring population")
    for label, bucket in detections.items():
        for image, _, box in bucket:
            if image not in population or (label == 14 and box != NO_FINDING):
                raise ValueError("invalid scoring image or No finding box")
            width, height = dimensions[image]
            if box[2] > width or box[3] > height:
                raise ValueError("scoring box exceeds original image dimensions")
    return sum(average_precision(detections.get(label, ()), truth[label]) for label in CLASSES) / 15
