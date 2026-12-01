"""公式 ZIP から実験に必要なバンド、教師、メタデータを展開する。"""

import argparse
import csv
import json
import os
from hashlib import sha256
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from contrail_data import BANDS, HARD, VOTES


def wanted(name: str) -> bool:
    parts = PurePosixPath(name).parts
    if len(parts) == 1:
        return name in ("train_metadata.json", "validation_metadata.json", "sample_submission.csv")
    if len(parts) != 3 or not parts[1].isascii() or not parts[1].isdigit():
        return False
    split, _, file = parts
    return (
        (split in ("train", "validation", "test") and file in BANDS)
        or (split in ("train", "validation") and file == HARD)
        or (split == "train" and file == VOTES)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    extract(args.archive, args.destination)


def extract(source: Path, destination: Path) -> None:
    if destination.exists():
        raise FileExistsError(destination)
    with (
        source.open("rb") as payload,
        ZipFile(payload) as archive,
        TemporaryDirectory(dir=destination.parent) as temp,
    ):
        entries = [item for item in archive.infolist() if wanted(item.filename)]
        names = {item.filename for item in entries}
        metadata = ("train_metadata.json", "validation_metadata.json", "sample_submission.csv")
        if len(names) != len(entries) or not set(metadata) <= names:
            raise ValueError("Official ZIP is incomplete or has duplicate entries")
        ids = {
            split: [row["record_id"] for row in json.loads(archive.read(f"{split}_metadata.json"))]
            for split in ("train", "validation")
        }
        preview = csv.DictReader(archive.read("sample_submission.csv").decode("utf-8").splitlines())
        if preview.fieldnames != ["record_id", "encoded_pixels"]:
            raise ValueError("Invalid sample submission columns")
        ids["test"] = [row["record_id"] for row in preview]
        required: set[str] = set(metadata)
        for split, keys in ids.items():
            if not keys or len(set(keys)) != len(keys):
                raise ValueError(f"Invalid official ID list: {split}")
            files = (
                (*BANDS, HARD, VOTES)
                if split == "train"
                else ((*BANDS, HARD) if split == "validation" else BANDS)
            )
            required.update(f"{split}/{key}/{file}" for key in keys for file in files)
        if names != required:
            raise ValueError(
                f"Official ZIP coverage differs: {len(required - names)} missing, {len(names - required)} extra"
            )
        staged = Path(temp) / "records"
        for index, item in enumerate(entries, 1):
            archive.extract(item, staged)
            if index % 5000 == 0:
                print(f"Extracted {index} / {len(entries)}", flush=True)
        inventory = {item.filename: [item.file_size, item.CRC] for item in entries}
        (staged / "extraction.json").write_text(
            json.dumps(
                {
                    "source": "https://www.kaggle.com/competitions/google-research-identify-contrails-reduce-global-warming/data",
                    "archive": source.name,
                    "archive_bytes": os.fstat(payload.fileno()).st_size,
                    "inventory": inventory,
                    "metadata_sha256": {
                        name: sha256(archive.read(name)).hexdigest() for name in metadata
                    },
                },
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        if destination.exists():
            raise FileExistsError(destination)
        staged.rename(destination)
    print(f"Extracted {len(entries)} official files", flush=True)


if __name__ == "__main__":
    main()
