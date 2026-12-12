"""Inspect the registered training images and inventory the official test bytes."""

import argparse
import hashlib
import io
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import cast
from zipfile import ZipFile

import numpy as np
import pydicom
from assets import Image, annotation_asset, dicom_bytes, load_active, registration
from PIL import Image as PILImage

from kumite.provenance import checked_bytes


def scan(
    path: Path, entries: list[tuple[str, Image | None]]
) -> list[tuple[str, dict[str, object], bytes]]:
    result: list[tuple[str, dict[str, object], bytes]] = []
    with ZipFile(path) as archive:
        for key, expected in entries:
            if expected is None:
                raw = archive.read(f"test/{key}.dicom")
                result.append((key, {"sha256": hashlib.sha256(raw).hexdigest()}, b""))
                continue
            raw = dicom_bytes(archive, key, expected)
            ds = pydicom.dcmread(io.BytesIO(raw))
            px = ds.pixel_array
            if px.ndim != 2 or px.shape != (ds.Rows, ds.Columns):
                raise ValueError("inconsistent grayscale dimensions")
            digest = hashlib.sha256(f"{px.shape}:{px.dtype}".encode())
            digest.update(px.tobytes())
            patient = str(ds.get("PatientID", "")).strip()
            if (
                digest.hexdigest() != expected["pixels"]
                or (hashlib.sha256(patient.encode()).hexdigest() if patient else "")
                != expected["patient"]
            ):
                raise ValueError("decoded identity differs")
            thumbnail = np.asarray(
                PILImage.fromarray(px.astype(np.float32)).resize(
                    (64, 64), PILImage.Resampling.BILINEAR
                ),
                dtype=np.float32,
            )
            lo, hi = np.percentile(thumbnail, (1, 99))
            if hi <= lo:
                raise ValueError("constant downsampled image")
            thumb = np.rint(np.clip((thumbnail - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
            if ds.PhotometricInterpretation == "MONOCHROME1":
                thumb = 255 - thumb
            metadata: dict[str, object] = {
                "rows": int(ds.Rows),
                "cols": int(ds.Columns),
                "min": int(px.min()),
                "max": int(px.max()),
                "patient_present": bool(patient),
            }
            for tag in (
                "PhotometricInterpretation",
                "BitsStored",
                "PixelRepresentation",
                "RescaleSlope",
                "RescaleIntercept",
                "WindowCenter",
                "WindowWidth",
            ):
                metadata[tag] = str(ds[tag].value) if tag in ds else None
            result.append((key, metadata, thumb.tobytes()))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("split", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("sample", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    expected = registration()
    bundle, _ = load_active(args.annotations, args.split, expected)
    import csv

    sample = checked_bytes(args.sample, annotation_asset(expected).files["sample_submission.csv"])
    test_ids = [row["image_id"] for row in csv.DictReader(io.StringIO(sample.decode("utf-8-sig")))]
    images = bundle["images"]
    with ZipFile(args.archive) as archive:
        entries = [
            (Path(name).stem, images[Path(name).stem] if name.startswith("train/") else None)
            for name in archive.namelist()
            if name.endswith(".dicom")
        ]
    if len(entries) != len(images) + len(test_ids) or set(dict(entries)) != set(images) | set(
        test_ids
    ):
        raise ValueError("official DICOM inventory differs")
    metadata: dict[str, dict[str, object]] = {}
    thumbnails: dict[str, bytes] = {}
    test: dict[str, str] = {}
    batches = [entries[pos : pos + 250] for pos in range(0, len(entries), 250)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for batch in pool.map(scan, [args.archive] * len(batches), batches):
            for key, meta, thumb in batch:
                if thumb:
                    metadata[key], thumbnails[key] = meta, thumb
                else:
                    test[key] = cast(str, meta["sha256"])
            print(f"Inspected {len(metadata)} training and {len(test)} test files", flush=True)
    output: Path = args.output
    output.mkdir(parents=True, exist_ok=False)
    (output / "dicom.json").write_text(
        json.dumps({"train": metadata, "test": test}, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output / "test-dicom.json").write_bytes(
        (json.dumps(test, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    )
    keys = sorted(thumbnails)
    pixels = np.frombuffer(b"".join(thumbnails[key] for key in keys), dtype=np.uint8)
    np.savez_compressed(output / "thumbs.npz", ids=keys, pixels=pixels.reshape(-1, 64, 64))


if __name__ == "__main__":
    main()
