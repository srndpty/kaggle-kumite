"""D 上の公式原本から、学習に許可した CSV だけを復元する。"""

import argparse
import shutil
import tempfile
from pathlib import Path
from zipfile import ZipFile, is_zipfile

SIZES = {
    "jigsaw-toxic-comment-train.csv": 95_538_001,
    "jigsaw-unintended-bias-train.csv": 860_317_123,
    "validation.csv": 3_178_555,
    "test.csv": 28_783_206,
    "sample_submission.csv": 627_019,
}


def restore(source: Path, data: Path) -> None:
    if any((data / name).exists() for name in SIZES):
        raise FileExistsError("Refusing to replace official CSVs")
    budget = sum((source / name).stat().st_size for name in (*SIZES, "test_labels.csv"))
    if budget > 2_000_000_000 or shutil.disk_usage(data).free < 33_000_000_000:
        raise ValueError("Official input or scratch capacity exceeds its allocation")
    with tempfile.TemporaryDirectory(dir=data) as folder:
        target = Path(folder)
        for name, expected in SIZES.items():
            raw = source / name
            saved = target / name
            if is_zipfile(raw):
                with ZipFile(raw) as archive:
                    if archive.namelist() != [name] or archive.getinfo(name).file_size != expected:
                        raise ValueError(f"Official ZIP inventory mismatch: {name}")
                    with archive.open(name) as stream, saved.open("xb") as output:
                        shutil.copyfileobj(stream, output)
            else:
                if raw.stat().st_size != expected:
                    raise ValueError(f"Official CSV size mismatch: {name}")
                shutil.copyfile(raw, saved)
            if saved.stat().st_size != expected:
                raise ValueError(f"Extracted CSV size mismatch: {name}")
        for name in SIZES:
            (target / name).rename(data / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    restore(args.archive, args.data)
