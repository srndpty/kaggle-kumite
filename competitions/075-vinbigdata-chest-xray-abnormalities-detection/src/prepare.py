"""Prepare and verify the #075 development and isolation split."""

import argparse
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import pydicom
from assets import Image, annotation_asset, annotation_rows, load_active, registration
from metric import annotation_truth

from kumite.provenance import checked_bytes
from kumite.quality_gates import SourceSpec

ROOT = Path(__file__).resolve().parents[1]
SEED = 75
HOLDOUT_FRACTION = 0.15
FOLDS = 3
SOURCE = SourceSpec(
    root=ROOT,
    files=(
        "quality-gates.toml",
        "registration.json",
        "src/prepare.py",
        "src/assets.py",
        "src/metric.py",
        "src/plan.py",
        "src/preprocess.py",
        "src/postprocess.py",
    ),
    settings={
        "split_version": registration()["split_version"],
        "seed": SEED,
        "holdout_fraction": HOLDOUT_FRACTION,
        "folds": FOLDS,
    },
    import_roots=("src",),
)


def groups(images: dict[str, Image]) -> dict[str, str]:
    parent = {key: key for key in images}

    def root(key: str) -> str:
        while parent[key] != key:
            key = parent[key]
        return key

    patients = {image["patient"] for image in images.values()} - {""}
    seen: dict[tuple[str, str], str] = {}
    for key, image in sorted(images.items()):
        identities = [("pixels", image["pixels"])]
        if len(patients) > 1 and image["patient"]:
            identities.append(("patient", image["patient"]))
        for identity in identities:
            previous = seen.setdefault(identity, key)
            parent[root(key)] = root(previous)
    return {key: root(key) for key in images}


def verify(images: dict[str, Image], expected: set[str]) -> None:
    if set(images) != expected:
        raise ValueError("split coverage differs from annotation image IDs")
    partitions: dict[str, set[str]] = defaultdict(set)
    for key, group in groups(images).items():
        partitions[group].add(images[key]["partition"])
    if any(len(values) != 1 for values in partitions.values()):
        raise ValueError("patient or duplicate image crosses partitions")
    if {image["partition"] for image in images.values()} != {
        "holdout",
        *(str(fold) for fold in range(FOLDS)),
    }:
        raise ValueError("split must populate holdout and all three folds")


def assign(images: dict[str, Image]) -> None:
    members: dict[str, list[str]] = defaultdict(list)
    for key, group in groups(images).items():
        members[group].append(key)
    ordered = sorted(members, key=lambda key: hashlib.sha256(f"{SEED}:{key}".encode()).digest())
    holdout_count = 0
    fold_sizes = [0] * FOLDS
    for group in ordered:
        count = len(members[group])
        if holdout_count < HOLDOUT_FRACTION * len(images):
            partition = "holdout"
            holdout_count += count
        else:
            fold = fold_sizes.index(min(fold_sizes))
            fold_sizes[fold] += count
            partition = str(fold)
        for key in members[group]:
            images[key]["partition"] = partition


def summarize(rows: list[dict[str, str]]) -> dict[str, object]:
    by_reader: dict[tuple[str, str], set[int]] = defaultdict(set)
    counts: Counter[int] = Counter()
    areas: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        label = int(row["class_id"])
        if label not in range(15):
            raise ValueError("invalid class")
        counts[label] += 1
        by_reader[row["image_id"], row["rad_id"]].add(label)
        if label != 14:
            x0, y0, x1, y1 = (float(row[c]) for c in ("x_min", "y_min", "x_max", "y_max"))
            if not all(map(math.isfinite, (x0, y0, x1, y1))) or not (0 <= x0 < x1 and 0 <= y0 < y1):
                raise ValueError("invalid raw annotation box")
            areas[label].append((x1 - x0) * (y1 - y0))
    readers: dict[str, list[set[int]]] = defaultdict(list)
    for (image_id, _), labels in by_reader.items():
        readers[image_id].append(labels)
    return {
        "annotations": len(rows),
        "images": len(readers),
        "class_counts": counts,
        "readers_per_image": Counter(map(len, readers.values())),
        "images_with_reader_disagreement": sum(
            any(labels != group[0] for labels in group[1:]) for group in readers.values()
        ),
        "box_area_median_px2": {key: median(values) for key, values in areas.items()},
    }


def scan_images(path: Path, members: list[tuple[str, str]]) -> dict[str, Image]:
    images: dict[str, Image] = {}
    with ZipFile(path) as archive:
        for key, member in members:
            raw = archive.read(member)
            dicom = pydicom.dcmread(io.BytesIO(raw))
            pixels = dicom.pixel_array
            digest = hashlib.sha256(f"{pixels.shape}:{pixels.dtype}".encode())
            digest.update(pixels.tobytes())
            patient = str(dicom.get("PatientID", "")).strip()
            images[key] = {
                "sha256": hashlib.sha256(raw).hexdigest(),
                "pixels": digest.hexdigest(),
                "patient": hashlib.sha256(patient.encode()).hexdigest() if patient else "",
                "partition": "",
            }
    return images


def image_inventory(path: Path, expected: set[str], workers: int) -> dict[str, Image]:
    members: dict[str, str] = {}
    with ZipFile(path) as archive:
        for member in archive.namelist():
            key = Path(member).stem
            if key not in expected or not member.lower().endswith(".dicom"):
                continue
            if key in members:
                raise ValueError(f"duplicate DICOM archive entry: {key}")
            members[key] = member
    if set(members) != expected:
        raise ValueError("DICOM archive coverage differs from annotation image IDs")
    entries = list(members.items())
    if workers == 1:
        return scan_images(path, entries)
    images: dict[str, Image] = {}
    batch_size = max(1, math.ceil(len(entries) / (4 * workers)))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [
            pool.submit(scan_images, path, entries[pos : pos + batch_size])
            for pos in range(0, len(entries), batch_size)
        ]
        for job in as_completed(jobs):
            images.update(job.result())
            print(f"Decoded {len(images)}/{len(entries)} DICOM images", flush=True)
    return images


def prepare(annotations: Path, archive: Path, output: Path, workers: int) -> None:
    digest = annotation_asset(registration()).files["train.csv"]
    rows = annotation_rows(checked_bytes(annotations, digest))
    expected = {row["image_id"] for row in rows}
    summary = summarize(rows)
    images = image_inventory(archive, expected, workers)
    assign(images)
    verify(images, expected)
    classes = annotation_truth(rows)
    summary["scoring_images_per_class"] = {
        partition: {
            label: sum(images[key]["partition"] == partition for key in class_truth)
            for label, class_truth in classes.items()
        }
        for partition in ("holdout", "0", "1", "2")
    }
    summary.update(
        {
            "partition_counts": Counter(image["partition"] for image in images.values()),
            "patient_id_present": sum(bool(image["patient"]) for image in images.values()),
            "distinct_patient_ids": len({image["patient"] for image in images.values()} - {""}),
            "pixel_duplicate_images": len(images)
            - len({image["pixels"] for image in images.values()}),
        }
    )
    bundle = {
        "split_version": registration()["split_version"],
        "annotations_sha256": digest,
        "eda": summary,
        "images": images,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(bundle, stream, sort_keys=True, indent=2)
        stream.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "verify", "eda"))
    parser.add_argument("annotations", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--split", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.command == "eda":
        print(
            json.dumps(
                summarize(
                    annotation_rows(
                        checked_bytes(args.annotations, registration()["annotations_sha256"])
                    )
                ),
                indent=2,
            )
        )
        return
    if args.split is None or (args.command == "prepare" and args.archive is None):
        parser.error("prepare requires --archive and --split; verify requires --split")
    if args.command == "prepare":
        prepare(args.annotations, args.archive, args.split, args.workers)
    else:
        bundle, rows = load_active(args.annotations, args.split, registration())
        images = bundle["images"]
        verify(images, {row["image_id"] for row in rows})
        expected = {key: image.copy() for key, image in images.items()}
        assign(expected)
        if images != expected:
            raise ValueError("isolated holdout or development folds differ from registered split")


if __name__ == "__main__":
    main()
