"""Stage 2 の公式 DICOM とアノテーションを監査して固定する。"""

import argparse
import csv
import hashlib
import io
import json
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
import PIL
import pydicom
import sklearn
from PIL import Image
from pydicom.pixels.processing import apply_modality_lut
from sklearn.model_selection import StratifiedGroupKFold

from kumite.provenance import array_sha256, file_sha256

COMP = Path(__file__).resolve().parents[1]
SEED = 42
SPLIT = "pneumonia-group-v1"
CACHE_SIDE = 768
LABELS = "stage_2_train_labels.csv"
CLASSES = "stage_2_detailed_class_info.csv"
SAMPLE = "stage_2_sample_submission.csv"


def versions() -> dict[str, str]:
    return {
        "numpy": np.__version__,
        "pydicom": pydicom.__version__,
        "pillow": PIL.__version__,
        "sklearn": sklearn.__version__,
        "generator": file_sha256(Path(__file__)),
    }


def normal_pixels(values: np.ndarray, photometric: str) -> np.ndarray:
    if values.ndim != 2 or photometric not in ("MONOCHROME1", "MONOCHROME2"):
        raise ValueError("Expected a single monochrome DICOM image")
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite DICOM pixels")
    lo, hi = np.percentile(values, [1, 99])
    if hi <= lo:
        return np.zeros(values.shape, dtype=np.uint8)
    normalized = np.clip((values.astype(np.float32) - lo) / (hi - lo), 0, 1)
    if photometric == "MONOCHROME1":
        normalized = 1 - normalized
    return np.rint(255 * normalized).astype(np.uint8)


def size_for(width: int, height: int, side: int) -> tuple[int, int]:
    longest = max(width, height)
    return max(1, round(width * side / longest)), max(1, round(height * side / longest))


def box_scale(boxes: np.ndarray, width: int, height: int, side: int) -> np.ndarray:
    new_w, new_h = size_for(width, height, side)
    return (boxes * [new_w / width, new_h / height, new_w / width, new_h / height]).astype(
        np.float32
    )


def read_csv(archive: ZipFile, name: str) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(archive.read(name).decode("utf-8-sig"))))


def inventory(archive: ZipFile) -> dict[str, dict[str, str]]:
    entries = archive.infolist()
    if sum(entry.file_size for entry in entries) > 8_000_000_000:
        raise ValueError("DICOM archive exceeds uncompressed budget")
    if len({entry.filename for entry in entries}) != len(entries):
        raise ValueError("Duplicate archive member")
    result: dict[str, dict[str, str]] = {"train": {}, "test": {}}
    for entry in entries:
        name = PurePosixPath(entry.filename)
        if name.is_absolute() or ".." in name.parts:
            raise ValueError("Unsafe archive member")
        for partition in result:
            if (
                len(name.parts) == 2
                and name.parts[0] == f"stage_2_{partition}_images"
                and name.suffix == ".dcm"
            ):
                result[partition][name.stem] = entry.filename
    return result


def grouped(rows: list[dict]) -> list[int]:
    parent = list(range(len(rows)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    keys: dict[tuple[str, str], int] = {}
    for i, row in enumerate(rows):
        for field in ("pixels", "patient"):
            value = row[field]
            if value:
                prior = keys.setdefault((field, value), i)
                parent[root(i)] = root(prior)
    return [root(i) for i in range(len(rows))]


def split_rows(rows: list[dict]) -> None:
    groups = np.asarray(grouped(rows))
    test_groups = {groups[i] for i, row in enumerate(rows) if row["partition"] == "test"}
    eligible = np.array(
        [
            i
            for i, row in enumerate(rows)
            if row["partition"] == "train" and groups[i] not in test_groups
        ]
    )
    labels = np.array([row["class"] for row in rows])
    hold_split = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    dev, hold = next(hold_split.split(eligible, labels[eligible], groups[eligible]))
    for i, row in enumerate(rows):
        row["group"], row["fold"] = int(groups[i]), -2
    for i in eligible[hold]:
        rows[i]["fold"] = -1
    dev_indices = eligible[dev]
    folds = StratifiedGroupKFold(3, shuffle=True, random_state=SEED)
    for fold, (_, val) in enumerate(
        folds.split(dev_indices, labels[dev_indices], groups[dev_indices])
    ):
        for i in dev_indices[val]:
            rows[i]["fold"] = fold
    if any(
        set(labels[[i for i, row in enumerate(rows) if row["fold"] == fold]])
        != set(labels[eligible])
        for fold in (-1, 0, 1, 2)
    ):
        raise ValueError("A partition lacks a detailed class")
    seen: dict[int, int] = {}
    for row in rows:
        if row["fold"] >= -1 and seen.setdefault(row["group"], row["fold"]) != row["fold"]:
            raise ValueError("Patient or image group crossed evaluation partitions")


def prepare(archive_path: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    if archive_path.stat().st_size > 8_000_000_000:
        raise ValueError("Official archive exceeds D allocation")
    output.parent.mkdir(parents=True, exist_ok=True)
    source = versions()
    digest = file_sha256(archive_path)
    with ZipFile(archive_path) as archive, tempfile.TemporaryDirectory(dir=output.parent) as folder:
        stage = Path(folder) / "ready"
        stage.mkdir()
        members = inventory(archive)
        labels: dict[str, list[list[float]]] = {}
        target: dict[str, int] = {}
        for row in read_csv(archive, LABELS):
            image_id, positive = row["patientId"], int(row["Target"])
            if target.setdefault(image_id, positive) != positive or positive not in (0, 1):
                raise ValueError("Conflicting image label")
            boxes = labels.setdefault(image_id, [])
            if positive:
                x, y, w, h = (float(row[k]) for k in ("x", "y", "width", "height"))
                boxes.append([x, y, x + w, y + h])
        classes = {}
        for row in read_csv(archive, CLASSES):
            image_id = row["patientId"]
            if classes.setdefault(image_id, row["class"]) != row["class"]:
                raise ValueError("Conflicting detailed class")
        test_ids = [row["patientId"] for row in read_csv(archive, SAMPLE)]
        if not (
            set(labels) == set(classes) == set(members["train"])
            and len(test_ids) == len(set(test_ids))
            and set(test_ids) == set(members["test"])
            and not set(labels) & set(test_ids)
        ):
            raise ValueError("Official labels, DICOMs or sample IDs disagree")
        expected = {"Lung Opacity": 1, "Normal": 0, "No Lung Opacity / Not Normal": 0}
        for image_id, detail in classes.items():
            if expected.get(detail) != target[image_id]:
                raise ValueError(f"Detailed class disagrees with Target: {image_id}")
        keys = [("train", name) for name in sorted(labels)] + [("test", name) for name in test_ids]
        if len(keys) * CACHE_SIDE**2 > 24_000_000_000:
            raise ValueError("Pixel cache exceeds C allocation")

        def decode(key: tuple[str, str]) -> tuple[dict, np.ndarray]:
            partition, image_id = key
            ds = pydicom.dcmread(io.BytesIO(archive.read(members[partition][image_id])))
            pixels = ds.pixel_array
            height, width = pixels.shape
            photometric = str(ds.PhotometricInterpretation)
            values = normal_pixels(apply_modality_lut(pixels, ds), photometric)
            result = np.asarray(
                Image.fromarray(values).resize(
                    size_for(width, height, CACHE_SIDE), Image.Resampling.BILINEAR
                )
            )
            boxes = labels.get(image_id, [])
            for x1, y1, x2, y2 in boxes:
                if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                    raise ValueError(f"Ground truth box outside image: {image_id}")
            patient = str(ds.get("PatientID", "")).strip()
            return {
                "id": image_id,
                "partition": partition,
                "class": classes.get(image_id, ""),
                "boxes": boxes,
                "width": width,
                "height": height,
                "polarity": photometric,
                "pixels": array_sha256(pixels),
                "patient": hashlib.sha256(patient.encode()).hexdigest() if patient else "",
            }, result

        array = np.lib.format.open_memmap(
            stage / "pixels.npy",
            mode="w+",
            dtype=np.uint8,
            shape=(len(keys), CACHE_SIDE, CACHE_SIDE),
        )
        records = []
        with ThreadPoolExecutor(max_workers=8) as executor:
            for start in range(0, len(keys), 64):
                for row, image in executor.map(decode, keys[start : start + 64]):
                    array[len(records), : image.shape[0], : image.shape[1]] = image
                    records.append(row)
                if start % 2048 == 0:
                    print(f"Decoded {len(records):,}/{len(keys):,}", flush=True)
        array.flush()
        del array
        split_rows(records)
        (stage / "rows.json").write_text(json.dumps(records, sort_keys=True), encoding="utf-8")
        if versions() != source or file_sha256(archive_path) != digest:
            raise ValueError("Source or archive changed during preparation")
        manifest = {
            "source": source,
            "official": digest,
            "split": SPLIT,
            "files": {name: file_sha256(stage / name) for name in ("pixels.npy", "rows.json")},
            "audit": {
                "patient_coverage": sum(bool(row["patient"]) for row in records),
                "unique_patients": len({row["patient"] for row in records if row["patient"]}),
                "pixel_duplicates": len(records) - len({row["pixels"] for row in records}),
                "polarity": dict(Counter(row["polarity"] for row in records)),
                "partitions": dict(
                    Counter(f"{row['partition']}/{row['fold']}/{row['class']}" for row in records)
                ),
                "boxes": sum(len(row["boxes"]) for row in records),
            },
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
        stage.rename(output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--output", type=Path, default=COMP / "outputs/prepared")
    args = cli.parse_args()
    prepare(args.archive, args.output)
