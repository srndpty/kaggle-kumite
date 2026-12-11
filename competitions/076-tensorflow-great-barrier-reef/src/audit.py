"""公式アノテーションと動画単位の分割を監査する。"""

import argparse
import ast
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import TypedDict
from zipfile import ZipFile, is_zipfile

from evaluation import Box, Frame, validate_label
from PIL import Image

from kumite.provenance import checked_bytes, file_sha256

COMP = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Annotation:
    image_id: str
    frame: Frame
    boxes: tuple[Box, ...]

    @property
    def image_path(self) -> str:
        return f"train_images/video_{self.frame.video}/{self.frame.index}.jpg"


def read_annotations(path: Path) -> list[Annotation]:
    raw = path.read_bytes()
    if is_zipfile(io.BytesIO(raw)):
        with ZipFile(io.BytesIO(raw)) as archive:
            raw = archive.read("train.csv")
    rows = []
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        frame = Frame(int(row["video_id"]), int(row["video_frame"]), int(row["sequence"]))
        image_id = row["image_id"]
        if image_id != f"{frame.video}-{frame.index}":
            raise ValueError(f"Image ID does not match its video and frame: {image_id}")
        boxes: tuple[Box, ...] = tuple(
            (float(box["x"]), float(box["y"]), float(box["width"]), float(box["height"]))
            for box in ast.literal_eval(row["annotations"])
        )
        rows.append(Annotation(image_id, frame, boxes))
    if not rows or len({row.image_id for row in rows}) != len(rows):
        raise ValueError("Annotations are empty or contain duplicate IDs")
    return sorted(rows, key=lambda row: row.frame)


def summarize(rows: Sequence[Annotation]) -> dict[str, int | float | None]:
    positive = sum(bool(row.boxes) for row in rows)
    areas = [width * height for row in rows for _, _, width, height in row.boxes]
    longest_empty = empty = gaps = 0
    previous: Frame | None = None
    for row in rows:
        frame = row.frame
        if previous != Frame(frame.video, frame.index - 1, frame.sequence):
            empty = 0
        if previous is not None and previous.video == frame.video:
            gaps += frame.index - previous.index - 1
        empty = 0 if row.boxes else empty + 1
        longest_empty = max(longest_empty, empty)
        previous = frame
    return {
        "frames": len(rows),
        "positive_frames": positive,
        "positive_fraction": positive / len(rows),
        "boxes": len(areas),
        "median_box_area_px": median(areas) if areas else None,
        "longest_negative_run": longest_empty,
        "missing_frames_inside_group": gaps,
    }


def decode_hash(raw: bytes, row: Annotation) -> str:
    with Image.open(io.BytesIO(raw)) as image:
        rgb = image.convert("RGB")
        for box in row.boxes:
            validate_label(box, *rgb.size)
        digest = hashlib.sha256(f"{rgb.width}x{rgb.height}:".encode("ascii"))
        digest.update(rgb.tobytes())
        return digest.hexdigest()


class Fold(TypedDict):
    validation_video: int
    train: list[str]
    validation: list[str]
    excluded_duplicates: list[str]


def split_videos(
    rows: Sequence[Annotation], pixel_hashes: dict[str, str], holdout: bool
) -> tuple[int | None, list[Fold]]:
    if pixel_hashes.keys() != {row.image_id for row in rows}:
        raise ValueError("Missing or unexpected frame hashes")
    counts = Counter(row.frame.video for row in rows)
    positive_videos = {row.frame.video for row in rows if row.boxes}
    held_out = min(positive_videos, key=lambda video: (counts[video], video)) if holdout else None
    videos = sorted(set(counts) - {held_out})
    if len(videos) < 2:
        raise ValueError("At least two development videos are required")
    held_hashes = {pixel_hashes[row.image_id] for row in rows if row.frame.video == held_out}
    development = [
        row
        for row in rows
        if row.frame.video != held_out and pixel_hashes[row.image_id] not in held_hashes
    ]
    folds: list[Fold] = []
    for video in videos:
        validation = [row.image_id for row in development if row.frame.video == video]
        validation_hashes = {pixel_hashes[image_id] for image_id in validation}
        train = []
        excluded = []
        for row in development:
            if row.frame.video != video:
                destination = excluded if pixel_hashes[row.image_id] in validation_hashes else train
                destination.append(row.image_id)
        if not train or not validation:
            raise ValueError(f"Empty training or validation fold for video {video}")
        folds.append(
            {
                "validation_video": video,
                "train": train,
                "validation": validation,
                "excluded_duplicates": excluded,
            }
        )
    return held_out, folds


def pixel_manifest(archive_path: Path, labels: Path, rows: Sequence[Annotation]) -> bytes:
    before = [file_sha256(path) for path in (archive_path, labels)]
    with ZipFile(archive_path) as archive:
        pixels = {row.image_id: decode_hash(archive.read(row.image_path), row) for row in rows}
    if before != [file_sha256(path) for path in (archive_path, labels)]:
        raise ValueError("Inputs changed during the pixel audit")
    document = {"archive_sha256": before[0], "annotations_sha256": before[1], "pixels": pixels}
    return (json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n").encode("ascii")


def checked_split(
    rows: Sequence[Annotation],
    split_path: Path,
    manifest: Path,
    digest: str,
    archive_hash: str,
    labels_hash: str,
) -> tuple[int, list[tuple[list[str], list[str]]]]:
    audited = json.loads(checked_bytes(manifest, digest))
    if (audited["archive_sha256"], audited["annotations_sha256"]) != (archive_hash, labels_hash):
        raise ValueError("Pixel audit does not match the official input hashes")
    holdout, folds = split_videos(rows, audited["pixels"], True)
    if holdout is None:
        raise ValueError("The isolated video is missing")
    expected = {"version": "video-v1", "holdout_video": holdout, "folds": folds}
    if json.loads(split_path.read_bytes()) != expected:
        raise ValueError("Invalid video-level split: frame coverage or duplicate exclusions differ")
    return holdout, [(fold["train"], fold["validation"]) for fold in folds]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    data = COMP / "data"
    rows = read_annotations(data / "train.csv")
    videos: dict[int, list[Annotation]] = defaultdict(list)
    sequences: dict[tuple[int, int], list[Annotation]] = defaultdict(list)
    for row in rows:
        videos[row.frame.video].append(row)
        sequences[row.frame.video, row.frame.sequence].append(row)
    result = {
        "videos": {str(video): summarize(items) for video, items in videos.items()},
        "sequences": {
            f"{video}:{seq}": summarize(items) for (video, seq), items in sequences.items()
        },
    }
    outputs = COMP / "outputs"
    outputs.mkdir(exist_ok=True)
    if not args.metadata_only:
        manifest = outputs / "pixels.json"
        if not manifest.exists():
            with manifest.open("xb") as stream:
                stream.write(
                    pixel_manifest(
                        data / "tensorflow-great-barrier-reef.zip", data / "train.csv", rows
                    )
                )
        audited = json.loads(
            checked_bytes(manifest, (COMP / "pixel-audit.sha256").read_text().strip())
        )
        held_out, folds = split_videos(rows, audited["pixels"], args.holdout)
        split = outputs / "splits.json"
        expected = {"version": "video-v1", "holdout_video": held_out, "folds": folds}
        if split.exists():
            if json.loads(split.read_bytes()) != expected:
                raise ValueError("Existing splits.json differs from the pixel audit")
        else:
            with split.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(json.dumps(expected, indent=2))
    (outputs / "audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["videos"], indent=2))


if __name__ == "__main__":
    main()
