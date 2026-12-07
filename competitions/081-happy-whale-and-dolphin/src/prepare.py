"""公式 CSV の読み取りと、全行を `new_individual` にしたダミー提出。"""

import csv
import json
from pathlib import Path

from metric import NEW_INDIVIDUAL

TRAIN_COLUMNS = ("image", "species", "individual_id")
SUBMISSION_COLUMNS = ("image", "predictions")


def read_header(path: Path) -> tuple[str, ...]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
    if not header:
        raise ValueError(f"ヘッダがありません: {path}")
    return tuple(header)


def load_train_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or tuple(reader.fieldnames) != TRAIN_COLUMNS:
            raise ValueError(
                f"train.csv の列が {TRAIN_COLUMNS} ではありません: {reader.fieldnames}"
            )
        rows = [{column: (row[column] or "").strip() for column in TRAIN_COLUMNS} for row in reader]
    if not rows:
        raise ValueError(f"学習行がありません: {path}")
    return rows


def summarize(rows: list[dict[str, str]]) -> dict[str, object]:
    """枚数、個体あたり枚数、種の一覧。画像ファイルが無くても CSV だけで数える。"""
    counts: dict[str, int] = {}
    species: set[str] = set()
    for row in rows:
        counts[row["individual_id"]] = counts.get(row["individual_id"], 0) + 1
        species.add(row["species"])
    return {
        "rows": len(rows),
        "individuals": len(counts),
        "species": sorted(species),
        "min_images_per_individual": min(counts.values()),
        "max_images_per_individual": max(counts.values()),
    }


def write_summary(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def official_paths(root: Path) -> tuple[Path, Path, Path, Path]:
    """公式 zip を `data/` に展開したときの train.csv、sample、学習画像、テスト画像。"""
    data = root / "data"
    return (
        data / "train.csv",
        data / "sample_submission.csv",
        data / "train_images",
        data / "test_images",
    )


def write_dummy_submission(sample_csv: Path, dest: Path) -> None:
    """sample の image 順を保ち、全行の予測を `new_individual` 1 件にする。"""
    with sample_csv.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "image" not in reader.fieldnames:
            raise ValueError("sample に image 列がありません")
        images = [(row["image"] or "").strip() for row in reader]
    if not images or any(not name for name in images):
        raise ValueError("sample の image が空です")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUBMISSION_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for image in images:
            writer.writerow({"image": image, "predictions": NEW_INDIVIDUAL})
