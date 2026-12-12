"""Reproduce the annotation and duplicate analyses before training."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import TypedDict, cast

import numpy as np
from assets import load_active, registration
from metric import annotation_truth, cross_reader_ious, reader_findings
from PIL import Image
from prepare import groups, verify

from kumite.provenance import file_sha256


class Metadata(TypedDict):
    rows: int
    cols: int
    min: int
    max: int


def quantiles(values: list[float]) -> list[float]:
    if not values:
        return []
    return [float(x) for x in np.quantile(values, (0, 0.05, 0.5, 0.95, 1))]


def window_summary(values: list[str | None]) -> dict[str, object]:
    numbers = [
        float(item)
        for value in values
        if value is not None
        for item in value.strip("[]").split(",")
    ]
    return {
        "missing_images": values.count(None),
        "multi_value_images": sum("," in value for value in values if value is not None),
        "value_quantiles": quantiles(numbers),
    }


def duplicates(path: Path, dest: Path) -> list[dict[str, object]]:
    with np.load(path) as data:
        ids = [str(x) for x in data["ids"]]
        thumbnails = data["pixels"]
    grids = np.stack([np.asarray(Image.fromarray(image).resize((9, 9))) for image in thumbnails])
    horizontal = grids[:, :8, 1:] > grids[:, :8, :-1]
    vertical = grids[:, 1:, :8] > grids[:, :-1, :8]
    bits = np.concatenate((horizontal.reshape(-1, 64), vertical.reshape(-1, 64)), axis=1)
    hashes = [int.from_bytes(row.tobytes()) for row in np.packbits(bits, axis=1)]
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index, value in enumerate(hashes):
        for band in range(5):
            buckets[band, (value >> (26 * band)) & ((1 << 26) - 1)].append(index)
    seen: set[tuple[int, int]] = set()
    pairs: list[dict[str, object]] = []
    for bucket in buckets.values():
        for i, j in combinations(bucket, 2):
            distance = (hashes[i] ^ hashes[j]).bit_count()
            if distance > 4 or (i, j) in seen:
                continue
            seen.add((i, j))
            diff = np.abs(thumbnails[i].astype(np.int16) - thumbnails[j])
            pairs.append(
                {
                    "left": ids[i],
                    "right": ids[j],
                    "distance": distance,
                    "mae": float(diff.mean()),
                    "q99": float(np.quantile(diff, 0.99)),
                }
            )
    pairs.sort(key=lambda pair: (cast(float, pair["mae"]), str(pair["left"])))
    shortlist = [
        pair
        for pair in pairs
        if cast(float, pair["mae"]) <= 2.55 and cast(float, pair["q99"]) <= 12
    ]
    if shortlist:
        # Local thumbnails are ignored by Git and contain no displayed identifiers.
        index = {key: i for i, key in enumerate(ids)}
        canvas = Image.new("L", (256, 128 * len(shortlist)))
        for row, pair in enumerate(shortlist):
            for column, key in enumerate(("left", "right")):
                thumb = Image.fromarray(thumbnails[index[str(pair[key])]]).resize((128, 128))
                canvas.paste(thumb, (column * 128, row * 128))
        canvas.save(dest)
    return pairs


def run(annotations: Path, split: Path, scan: Path) -> dict[str, object]:
    bundle, rows = load_active(annotations, split, registration())
    images = bundle["images"]
    verify(images, {row["image_id"] for row in rows})
    metadata = json.loads((scan / "dicom.json").read_text(encoding="utf-8"))["train"]
    if set(metadata) != set(images):
        raise ValueError("DICOM metadata coverage differs from the active split")
    findings = reader_findings(rows)
    truth, exact = annotation_truth(rows), annotation_truth(rows, exact=True)
    reader_stats: dict[int, dict[str, object]] = {}
    for label in range(14):
        pairs = [
            value
            for by_class in findings.values()
            if label in by_class
            for value in cross_reader_ious(by_class[label])
        ]
        reader_stats[label] = {
            "all_pairs": len(pairs),
            "positive_overlap": sum(value > 0 for value in pairs),
            "ge_0_5": sum(value >= 0.5 for value in pairs),
            "iou_quantiles": quantiles(pairs),
            "bins_lt_025_lt_05_lt_075_le_1": np.histogram(pairs, bins=(0, 0.25, 0.5, 0.75, 1))[
                0
            ].tolist(),
            "exact_boxes": sum(map(len, exact[label].values())),
            "merged_boxes": sum(map(len, truth[label].values())),
        }
    anomalies: dict[str, object] = {}
    out_of_bounds = []
    for row in rows:
        if int(row["class_id"]) == 14:
            continue
        meta = metadata[row["image_id"]]
        if float(row["x_max"]) > meta["cols"] or float(row["y_max"]) > meta["rows"]:
            out_of_bounds.append(row)
    anomalies["box_out_of_bounds"] = len(out_of_bounds)
    anomalies["box_out_of_bounds_images"] = len({row["image_id"] for row in out_of_bounds})
    anomalies["pixel_outside_declared_range"] = sum(
        not (
            (0 if item["PixelRepresentation"] == "0" else -(2 ** (int(item["BitsStored"]) - 1)))
            <= item["min"]
            <= item["max"]
            <= 2 ** (int(item["BitsStored"]) - int(item["PixelRepresentation"])) - 1
        )
        for item in metadata.values()
    )
    anomalies["constant_images"] = sum(item["min"] == item["max"] for item in metadata.values())
    partitions: dict[str, object] = {}
    for partition in ("0", "1", "2", "holdout"):
        members = {key for key, image in images.items() if image["partition"] == partition}
        per_class: dict[int, dict[str, object]] = {}
        for label, by_image in truth.items():
            positives = members & by_image.keys()
            area = (
                [
                    (x1 - x0) * (y1 - y0) / (metadata[key]["cols"] * metadata[key]["rows"])
                    for key in sorted(positives)
                    for x0, y0, x1, y1 in by_image[key]
                ]
                if label != 14
                else []
            )
            per_class[label] = {
                "positive_images": len(positives),
                "bbox_count": sum(len(by_image[key]) for key in positives),
                "positive_rate": len(positives) / len(members),
                "normalized_area_quantiles": quantiles(area),
            }
        partitions[partition] = {
            "images": len(members),
            "by_class": per_class,
            "no_finding_rate": per_class[14]["positive_rate"],
            "multi_finding_images": sum(len(findings[key]) > 1 for key in members),
            "width_quantiles": quantiles([metadata[key]["cols"] for key in members]),
            "height_quantiles": quantiles([metadata[key]["rows"] for key in members]),
        }
    pairs = duplicates(scan / "thumbs.npz", scan / "candidates.png")
    (scan / "candidate-pairs.json").write_text(json.dumps(pairs, indent=2) + "\n", encoding="utf-8")
    group_map = groups(images)
    shortlist = [
        pair
        for pair in pairs
        if cast(float, pair["mae"]) <= 2.55 and cast(float, pair["q99"]) <= 12
    ]
    return {
        "input_sha256": {
            "split": registration()["split_sha256"],
            "annotations": registration()["annotations_sha256"],
            "dicom": file_sha256(scan / "dicom.json"),
            "thumbnails": file_sha256(scan / "thumbs.npz"),
            "scoring_source": file_sha256(Path(__file__).with_name("metric.py")),
            "audit_source": file_sha256(Path(__file__).with_name("audit_images.py")),
            "eda_source": file_sha256(Path(__file__)),
        },
        "quantiles": [0, 0.05, 0.5, 0.95, 1],
        "readers": reader_stats,
        "partitions": partitions,
        "anomalies": anomalies,
        "dicom": {
            "ranges": {
                key: quantiles([item[key] for item in metadata.values()])
                for key in ("min", "max", "rows", "cols")
            },
            "tags": {
                tag: (
                    window_summary([item[tag] for item in metadata.values()])
                    if tag in ("WindowCenter", "WindowWidth")
                    else dict(Counter(str(item[tag]) for item in metadata.values()))
                )
                for tag in (
                    "PhotometricInterpretation",
                    "BitsStored",
                    "PixelRepresentation",
                    "RescaleSlope",
                    "RescaleIntercept",
                    "WindowCenter",
                    "WindowWidth",
                )
            },
            "patient_id_present": sum(bool(item["patient_present"]) for item in metadata.values()),
        },
        "near_duplicate_audit": {
            "hash_candidates": len(pairs),
            "intensity_shortlist": len(shortlist),
            "shortlisted_existing_groups": sum(
                group_map[str(pair["left"])] == group_map[str(pair["right"])] for pair in shortlist
            ),
            "shortlisted_cross_partition": sum(
                images[str(pair["left"])]["partition"] != images[str(pair["right"])]["partition"]
                for pair in shortlist
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("split", type=Path)
    parser.add_argument("scan", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = run(args.annotations, args.split, args.scan)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
