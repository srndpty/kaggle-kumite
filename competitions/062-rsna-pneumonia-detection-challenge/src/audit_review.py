"""保存済み #062 成果物と公式 ZIP のレビュー監査。"""

import argparse
import csv
import io
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pydicom
from experiment import (
    OUTPUT,
    P4,
    THRESHOLDS,
    WEIGHT_SHA256,
    audit,
    model_dependencies,
    plan_for,
)
from model import MAX_BOXES, validate_prediction_batch
from prepare import CLASSES, COMP, LABELS, SAMPLE, inventory, normal_pixels, read_csv
from pydicom.pixels.processing import apply_modality_lut

from kumite.crossfit import folds_to_splits
from kumite.provenance import checked_bytes, file_sha256
from kumite.quality_gates import dense_oof, verify_export, verify_selection
from kumite.runs import RunStore


def reference_image(truth: list, predictions: np.ndarray) -> list[float]:
    ordered = sorted(predictions.tolist(), key=lambda box: -box[4])
    if not truth and not ordered:
        return []

    def overlap(a: list, b: list) -> float:
        intersection = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
            0.0, min(a[3], b[3]) - max(a[1], b[1])
        )
        union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
        return intersection / (union - intersection)

    result = []
    for threshold in THRESHOLDS:
        unused = list(truth)
        hits = 0
        for box in ordered:
            if not unused:
                break
            overlaps = [overlap(box, target) for target in unused]
            index = max(range(len(overlaps)), key=overlaps.__getitem__)
            if overlaps[index] > threshold:
                hits += 1
                unused.pop(index)
        result.append(hits / (len(truth) + len(ordered) - hits))
    return result


def summarize(predictions: list[np.ndarray], sizes: list[tuple[int, int]]) -> dict:
    counts = [len(p) for p in predictions]
    scores, areas = [], []
    for p, (w, h) in zip(predictions, sizes, strict=True):
        scores.extend(p[:, 4].tolist())
        areas.extend(((p[:, 2] - p[:, 0]) * (p[:, 3] - p[:, 1]) / (w * h)).tolist())
    return {
        "images": len(counts),
        "predicted_positive": sum(n > 0 for n in counts),
        "boxes": sum(counts),
        "score_quantiles": np.quantile(scores, [0.1, 0.5, 0.9]).tolist(),
        "area_quantiles": np.quantile(areas, [0.1, 0.5, 0.9]).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    fixed = OUTPUT / "fixed-split"
    manifest_path = fixed / "manifest.json"
    data_hash = file_sha256(manifest_path)
    manifest = json.loads(manifest_path.read_bytes())
    if file_sha256(args.archive) != manifest["official"]:
        raise ValueError("Official ZIP fingerprint differs")
    rows = json.loads(checked_bytes(fixed / "rows.json", manifest["files"]["rows.json"]))
    dev = np.array([i for i, r in enumerate(rows) if r["fold"] >= 0])
    hold = np.array([i for i, r in enumerate(rows) if r["fold"] == -1])
    splits = folds_to_splits(np.array([rows[i]["fold"] for i in dev]))

    def score(ids: np.ndarray, values: np.ndarray) -> float:
        validate_prediction_batch(values, len(ids), dtype=np.float64)
        result = audit(rows, ids, values)["all"]["map"]
        if not isinstance(result, float):
            raise ValueError("No scorable images")
        return result

    store = RunStore(COMP)
    assess = dense_oof(
        dev, splits, score, expected_shape=(len(dev), MAX_BOXES, 5), data_hash=data_hash
    )
    p4, _ = plan_for("p4", WEIGHT_SHA256, None)
    parent = verify_selection(store, p4, OUTPUT / "selection.json", assess).winner
    p6, _ = plan_for("p6", WEIGHT_SHA256, parent)
    chosen = verify_selection(store, p6, OUTPUT / "selection-p6.json", assess).winner
    for run, donor in (
        ("E01", "E00"),
        ("E02", "E00"),
        ("S01", "E03" if P4[parent].side == 768 else "E00"),
    ):
        for name, digest in model_dependencies(
            store, run, donor, data_hash, WEIGHT_SHA256, len(splits)
        ).items():
            if store.record(run).inputs[name] != digest:
                raise ValueError("Historical input digest differs")
    export = RunStore(OUTPUT / "exports")
    verify_export(export, "F00")
    results = {}
    for label, ids, path in (
        ("oof", dev, store.artifact_path(chosen, "oof.npy")),
        ("holdout", hold, export.artifact_path("F00", "holdout.npy")),
    ):
        values = np.load(path, allow_pickle=False)
        validate_prediction_batch(
            values, len(ids), dtype=np.float64 if label == "oof" else np.float32
        )
        predicted = [p[p[:, 4] > 0].astype(np.float64) for p in values]
        scores = [
            reference_image(rows[i]["boxes"], boxes)
            for i, boxes in zip(ids, predicted, strict=True)
        ]
        reference = np.mean([s for s in scores if s], axis=0)
        actual = audit(rows, ids, values)["all"]["iou_scores"]
        if not isinstance(actual, list):
            raise ValueError("Missing per-threshold scores")
        np.testing.assert_allclose(reference, actual, atol=1e-12, rtol=0)
        results[label] = summarize(predicted, [(rows[i]["width"], rows[i]["height"]) for i in ids])
    test = [r for r in rows if r["partition"] == "test"]
    with (
        ZipFile(args.archive) as z,
        export.artifact_path("F00", "submission.csv").open(newline="", encoding="utf8") as f,
    ):
        expected = {"Lung Opacity": 1, "Normal": 0, "No Lung Opacity / Not Normal": 0}
        classes = {r["patientId"]: r["class"] for r in read_csv(z, CLASSES)}
        assert all(
            expected[classes[r["patientId"]]] == int(r["Target"]) for r in read_csv(z, LABELS)
        )
        reader = csv.DictReader(f)
        submitted = list(reader)
        assert reader.fieldnames == ["patientId", "PredictionString"]
        assert (
            [r["patientId"] for r in submitted]
            == [r["id"] for r in test]
            == [r["patientId"] for r in read_csv(z, SAMPLE)]
        )
        predicted = []
        for row, record in zip(submitted, test, strict=True):
            boxes = np.array([float(v) for v in row["PredictionString"].split()]).reshape(-1, 5)
            score_value, x, y, w, h = boxes.T
            assert np.isfinite(boxes).all() and ((score_value >= 0.25) & (score_value <= 1.0)).all()
            assert ((x >= 0) & (y >= 0) & (w > 0) & (h > 0)).all()
            assert ((x + w <= record["width"] + 1e-6) & (y + h <= record["height"] + 1e-6)).all()
            predicted.append(np.column_stack((x, y, x + w, y + h, score_value)))
        results["test"] = summarize(predicted, [(r["width"], r["height"]) for r in test])
        members = inventory(z)
        for partition, names in members.items():
            ordered_ids = sorted(names)
            rng = np.random.default_rng(42)
            sampled = [ordered_ids[i] for i in rng.choice(len(names), 300, replace=False)]
            view, sex, size = Counter(), Counter(), Counter()
            ages = []
            intensity = []
            for image_id in sampled:
                ds = pydicom.dcmread(io.BytesIO(z.read(names[image_id])))
                view[str(ds.get("ViewPosition", "") or "missing")] += 1
                sex[str(ds.get("PatientSex", "") or "missing")] += 1
                age = str(ds.get("PatientAge", ""))
                if age.isdecimal():
                    ages.append(int(age))
                size[f"{ds.Rows}x{ds.Columns}"] += 1
                raw = apply_modality_lut(ds.pixel_array, ds)
                scaled = normal_pixels(raw, str(ds.PhotometricInterpretation))
                intensity.append([raw.mean(), raw.std(), scaled.mean(), scaled.std()])
            results[f"dicom_{partition}"] = {
                "view": dict(view),
                "sex": dict(sex),
                "age_available": len(ages),
                "age_quartiles": np.quantile(ages, [0.25, 0.5, 0.75]).tolist() if ages else None,
                "size": dict(size),
                "median_image_mean_std_raw_then_scaled": np.median(intensity, axis=0).tolist(),
            }
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
