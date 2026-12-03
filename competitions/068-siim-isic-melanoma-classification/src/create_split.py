"""公式入力と重複辺から固定分割を作成・照合する。"""

import argparse
import csv
import hashlib
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path

from split import SEED, SPLIT_VERSION, split_rows

from kumite.provenance import file_sha256

CSV_NAMES = ("train.csv", "test.csv", "sample_submission.csv")


def records(payload: bytes, columns: tuple[str, ...] = ()) -> list[dict[str, str]]:
    reader = csv.DictReader(io.StringIO(payload.decode("utf-8-sig")))
    if columns and tuple(reader.fieldnames or ()) != columns:
        raise ValueError(f"Expected CSV columns: {columns}")
    return list(reader)


@dataclass(frozen=True)
class Audit:
    csvs: tuple[bytes, ...]
    images: dict[str, str]
    split: bytes
    document: bytes
    legacy_hash: str


def audit_inputs(data: Path, reviewed: Path, split_name: str) -> Audit:
    csvs = tuple((data / name).read_bytes() for name in CSV_NAMES)
    train, test = (records(payload) for payload in csvs[:2])
    official = (data / "official-duplicates.csv").read_bytes()
    manual = reviewed.read_bytes()
    pairs = [
        (r["image_name_1"], r["image_name_2"])
        for r in records(official, ("image_name_1", "image_name_2"))
    ] + [(r["image_a"], r["image_b"]) for r in records(manual, ("image_a", "image_b"))]
    images: dict[str, str] = {}
    first: dict[str, str] = {}
    test_matches: list[tuple[str, str]] = []
    ids = [r["image_name"] for r in train]
    for partition, rows in (("train", train), ("test", test)):
        for row in rows:
            image = row["image_name"]
            if re.fullmatch(r"ISIC_[0-9]+", image) is None:
                raise ValueError(f"Invalid image ID: {image}")
            key = f"{partition}/{image}.jpg"
            digest = file_sha256(data / "jpeg" / key)
            if key in images:
                raise ValueError(f"Duplicate image ID: {key}")
            images[key] = digest
            if partition == "train":
                earlier = first.setdefault(digest, image)
                if earlier != image:
                    pairs.append((earlier, image))
            elif digest in first:
                test_matches.append((first[digest], image))
    assignments = split_rows(
        ids, [r["patient_id"] for r in train], [int(r["target"]) for r in train], pairs
    )
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(("image_name", "group_id", "fold"))
    writer.writerows(assignments)
    split = stream.getvalue().encode()
    csv_hashes = {
        name: hashlib.sha256(payload).hexdigest()
        for name, payload in zip(CSV_NAMES, csvs, strict=True)
    }
    split_hash = hashlib.sha256(split).hexdigest()
    legacy = hashlib.sha256()
    for name, digest in [
        *csv_hashes.items(),
        (split_name, split_hash),
        *((Path(key).name, digest) for key, digest in images.items()),
    ]:
        legacy.update(f"{name}:{digest}\n".encode())
    document = {
        "version": SPLIT_VERSION,
        "seed": SEED,
        "sources": {
            name: file_sha256(Path(__file__).with_name(name))
            for name in ("split.py", "create_split.py")
        },
        "csvs": csv_hashes,
        "official_duplicates": hashlib.sha256(official).hexdigest(),
        "reviewed_duplicates": hashlib.sha256(manual).hexdigest(),
        "pairs": pairs,
        "train_test_exact_matches": test_matches,
        "images": images,
        "split": split_hash,
    }
    return Audit(
        csvs,
        images,
        split,
        (json.dumps(document, sort_keys=True) + "\n").encode(),
        legacy.hexdigest(),
    )


def audit_path(split: Path) -> Path:
    return split.with_suffix(".audit.json")


def create_split(data: Path, reviewed_pairs: Path, output: Path) -> None:
    audit = audit_inputs(data, reviewed_pairs, output.name)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and output.read_bytes() != audit.split:
        raise ValueError("Saved split disagrees with independently rebuilt duplicate audit")
    if not output.exists():
        with output.open("xb") as stream:
            stream.write(audit.split)
    with audit_path(output).open("xb") as stream:
        stream.write(audit.document)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reviewed_pairs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    create_split(Path(__file__).resolve().parents[1] / "data", args.reviewed_pairs, args.output)


if __name__ == "__main__":
    main()
