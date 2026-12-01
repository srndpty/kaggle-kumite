"""公式 ZIP から実験に必要なバンド、教師、メタデータを展開する。"""

import argparse
from pathlib import Path, PurePosixPath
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
    with ZipFile(args.archive) as archive:
        entries = [item for item in archive.infolist() if wanted(item.filename)]
        if len(entries) < 1000 or len({item.filename for item in entries}) != len(entries):
            raise ValueError("Official ZIP is incomplete or has duplicate entries")
        for index, item in enumerate(entries, 1):
            archive.extract(item, args.destination)
            if index % 5000 == 0:
                print(f"Extracted {index} / {len(entries)}", flush=True)
    print(f"Extracted {len(entries)} official files", flush=True)


if __name__ == "__main__":
    main()
