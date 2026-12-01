"""保存したスライス予測を Dice と正規化 3D Hausdorff で採点する。"""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from gi_data import CLASSES, Slice, decode_rle
from numpy.typing import NDArray
from scipy.ndimage import distance_transform_edt

METRIC = "dice-hd3d-local-v1"


@dataclass
class PatientScore:
    dice_sum: float = 0.0
    slice_classes: int = 0
    hd_sum: float = 0.0
    visit_classes: int = 0


def dice(truth: NDArray[np.bool_], prediction: NDArray[np.bool_]) -> float:
    area = int(truth.sum() + prediction.sum())
    return float(2 * np.count_nonzero(truth & prediction) / area) if area else 0.0


def hausdorff_score(truth: NDArray[np.bool_], prediction: NDArray[np.bool_]) -> float:
    if not truth.any() or not prediction.any():
        return float(not truth.any() and not prediction.any())
    spacing = tuple(1 / max(length - 1, 1) for length in truth.shape)
    crop = tuple(
        slice(int(indices.min()), int(indices.max()) + 1)
        for indices in np.nonzero(truth | prediction)
    )
    truth = truth[crop]
    prediction = prediction[crop]
    forward = np.asarray(distance_transform_edt(~truth, sampling=spacing))[prediction].max()
    reverse = np.asarray(distance_transform_edt(~prediction, sampling=spacing))[truth].max()
    return float(1 - max(forward, reverse) / np.sqrt(3))


def assess_masks(
    scans: dict[str, Slice],
    folds: dict[str, int],
    labels: dict[tuple[str, str], str],
    rows: list[dict[str, object]],
    patients: dict[str, PatientScore] | None = None,
    visits_out: list[tuple[str, bool, bool, float, float]] | None = None,
) -> tuple[list[float], float]:
    expected_ids = sorted(scans)
    visits: dict[tuple[str, int], list[tuple[Slice, list[str]]]] = defaultdict(list)
    for key, row in zip(expected_ids, rows, strict=True):
        masks = row.get("masks")
        fold = folds[key]
        if (
            row.get("id") != key
            or row.get("fold") != fold
            or not isinstance(masks, list)
            or len(masks) != len(CLASSES)
            or not all(isinstance(mask, str) for mask in masks)
        ):
            raise ValueError(f"OOF の ID、fold または RLE が不正です: {key}")
        visits[(scans[key].visit, fold)].append((scans[key], masks))

    dice_scores: list[list[float]] = [[] for _ in range(4)]
    distance_scores: list[list[float]] = [[] for _ in range(4)]
    for (_, fold), entries in visits.items():
        first = min(scan.number for scan, _ in entries)
        last = max(scan.number for scan, _ in entries)
        height, width = entries[0][0].height, entries[0][0].width
        for index, region in enumerate(CLASSES):
            truth = np.zeros((last - first + 1, height, width), dtype=np.bool_)
            prediction = np.zeros_like(truth)
            slice_dice: list[float] = []
            for scan, masks in entries:
                if (scan.height, scan.width) != (height, width):
                    raise ValueError(f"撮像日内で画像寸法が一致しません: {scan.visit}")
                z = scan.number - first
                truth[z] = decode_rle(labels[scan.key, region], height, width)
                prediction[z] = decode_rle(masks[index], height, width)
                slice_dice.append(dice(truth[z], prediction[z]))
            distance = hausdorff_score(truth, prediction)
            if visits_out is not None:
                visits_out.append(
                    (
                        entries[0][0].visit,
                        bool(truth.any()),
                        bool(prediction.any()),
                        dice(truth, prediction),
                        distance,
                    )
                )
            dice_scores[fold].extend(slice_dice)
            distance_scores[fold].append(distance)
            if patients is not None:
                patient = patients.setdefault(entries[0][0].patient, PatientScore())
                patient.dice_sum += sum(slice_dice)
                patient.slice_classes += len(slice_dice)
                patient.hd_sum += distance
                patient.visit_classes += 1

    fold_scores = [
        float(0.4 * np.mean(ds) + 0.6 * np.mean(hs))
        for ds, hs in zip(dice_scores, distance_scores, strict=True)
    ]
    overall = float(
        0.4 * np.mean([value for fold in dice_scores for value in fold])
        + 0.6 * np.mean([value for fold in distance_scores for value in fold])
    )
    return fold_scores, overall
