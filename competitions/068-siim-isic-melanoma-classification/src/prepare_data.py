"""公式 ISIC JPEG ZIP を Kaggle の画像 ID と照合して展開する。"""

import argparse
import csv
import hashlib
import json
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

from PIL import Image

ZIP_LIMIT = 120_000_000_000
EXTRACT_LIMIT = 120_000_000_000
WORK_RESERVE = 20_000_000_000


def inventory(archive: ZipFile, expected: set[str]) -> dict[str, ZipInfo]:
    members: dict[str, ZipInfo] = {}
    for info in archive.infolist():
        name = PurePosixPath(info.filename).name
        if info.is_dir() or re.fullmatch(r"ISIC_[0-9]+\.jpg", name) is None:
            continue
        image_id = name.removesuffix(".jpg")
        if image_id in members or info.file_size <= 0:
            raise ValueError(f"Invalid archive member: {info.filename}")
        members[image_id] = info
    if members.keys() != expected:
        raise ValueError(
            f"JPEG IDs differ from official CSV: {len(expected - members.keys())} missing, "
            f"{len(members.keys() - expected)} unexpected"
        )
    return members


def expected_ids(data: Path, split: str) -> set[str]:
    with (data / f"{split}.csv").open(encoding="utf-8-sig", newline="") as stream:
        ordered_ids = [row["image_name"] for row in csv.DictReader(stream)]
    ids = set(ordered_ids)
    if not ids or len(ids) != len(ordered_ids):
        raise ValueError(f"Invalid {split}.csv image IDs")
    return ids


def prepare(train_zip: Path, test_zip: Path, data: Path, *, extract: bool) -> None:
    zip_bytes = train_zip.stat().st_size + test_zip.stat().st_size
    if zip_bytes > ZIP_LIMIT:
        raise ValueError("ZIP archives exceed 120 GB")
    with ExitStack() as stack:
        archives = {
            "train": stack.enter_context(ZipFile(train_zip)),
            "test": stack.enter_context(ZipFile(test_zip)),
        }
        members = {
            split: inventory(archive, expected_ids(data, split))
            for split, archive in archives.items()
        }
        total = sum(info.file_size for items in members.values() for info in items.values())
        print(f"ZIP: {zip_bytes:,} bytes; extract: {total:,} bytes")
        if total > EXTRACT_LIMIT:
            raise ValueError("Selected members exceed 120 GB")
        if not extract:
            return
        if shutil.disk_usage(data.resolve()).free < total + WORK_RESERVE:
            raise ValueError("Insufficient free space for extraction and working files")
        destination = data / "jpeg"
        if destination.exists():
            raise FileExistsError(destination)
        with (
            TemporaryDirectory(prefix=".jpeg-", dir=data) as staging,
            ThreadPoolExecutor(max_workers=8) as pool,
        ):
            ready = Path(staging) / "jpeg"
            fingerprints: dict[str, str] = {}
            for split, archive in archives.items():
                (ready / split).mkdir(parents=True)

                def unpack(
                    item: tuple[str, ZipInfo], archive: ZipFile = archive, split: str = split
                ) -> tuple[str, str]:
                    image_id, member = item
                    payload = archive.read(member)
                    with Image.open(BytesIO(payload), formats=("JPEG",)) as image:
                        image.load()
                    key = f"{split}/{image_id}.jpg"
                    (ready / key).write_bytes(payload)
                    return key, hashlib.sha256(payload).hexdigest()

                fingerprints.update(pool.map(unpack, members[split].items()))
            (ready / "manifest.json").write_text(
                json.dumps(fingerprints, sort_keys=True) + "\n", encoding="utf-8"
            )
            ready.rename(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_zip", type=Path)
    parser.add_argument("test_zip", type=Path)
    parser.add_argument("--extract", action="store_true")
    args = parser.parse_args()
    prepare(
        args.train_zip,
        args.test_zip,
        Path(__file__).resolve().parents[1] / "data",
        extract=args.extract,
    )


if __name__ == "__main__":
    main()
