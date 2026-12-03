"""公式 CSV と画像から固定分割を作成する。"""

import argparse
import csv
import hashlib
from pathlib import Path

from split import split_rows


def create_split(data: Path, reviewed_pairs: Path, output: Path) -> None:
    with (data / "train.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    image_ids = [row["image_name"] for row in rows]
    with reviewed_pairs.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["image_a", "image_b"]:
            raise ValueError("Expected reviewed duplicate columns image_a,image_b")
        pairs = [(row["image_a"], row["image_b"]) for row in reader]
    with (data / "official-duplicates.csv").open(encoding="utf-8-sig", newline="") as stream:
        official = csv.DictReader(stream)
        if official.fieldnames != ["image_name_1", "image_name_2"]:
            raise ValueError("Invalid official duplicate list")
        pairs.extend((row["image_name_1"], row["image_name_2"]) for row in official)
    first_by_hash: dict[str, str] = {}
    for image in image_ids:
        with (data / "jpeg" / "train" / f"{image}.jpg").open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        first = first_by_hash.setdefault(digest, image)
        if first != image:
            pairs.append((first, image))

    assignments = split_rows(
        image_ids, [row["patient_id"] for row in rows], [int(row["target"]) for row in rows], pairs
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("image_name", "group_id", "fold"))
        writer.writerows(assignments)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reviewed_pairs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    create_split(Path(__file__).resolve().parents[1] / "data", args.reviewed_pairs, args.output)


if __name__ == "__main__":
    main()
