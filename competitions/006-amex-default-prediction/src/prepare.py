"""公式原本から顧客単位の特徴・固定分割を作り、同時に公開する。"""

import argparse
import csv
import json
import shutil
import tempfile
from pathlib import Path
from zipfile import ZipFile, is_zipfile

import numpy as np
import polars as pl
import sklearn
from sklearn.model_selection import StratifiedKFold, train_test_split

from kumite.provenance import file_sha256

COMP = Path(__file__).resolve().parents[1]
ID = "customer_ID"
DATE = "S_2"
SEED = 42
SPLIT = "customer-history-v1"
SIZES = {
    "sample_submission.csv": 61_949_630,
    "train_labels.csv": 30_747_190,
    "train_data.csv": 16_393_283_688,
    "test_data.csv": 33_824_849_227,
}
CATS = ("B_30", "B_38", "D_114", "D_116", "D_117", "D_120", "D_126", "D_63", "D_64", "D_66", "D_68")
C_BUDGET = 70_000_000_000


def preparation_versions() -> dict[str, str]:
    return {"polars": pl.__version__, "numpy": np.__version__, "sklearn": sklearn.__version__}


def unpack(original: Path, destination: Path) -> None:
    expected = SIZES[original.name]
    if is_zipfile(original):
        with ZipFile(original) as archive:
            if (
                archive.namelist() != [original.name]
                or archive.getinfo(original.name).file_size != expected
            ):
                raise ValueError(f"Unexpected archive inventory: {original.name}")
            with archive.open(original.name) as source, destination.open("xb") as target:
                shutil.copyfileobj(source, target, 4 << 20)
    else:
        if original.stat().st_size != expected:
            raise ValueError(f"Unexpected CSV size: {original.name}")
        shutil.copyfile(original, destination)
    if destination.stat().st_size != expected:
        raise ValueError(f"Incomplete extraction: {original.name}")


def require_ids(frame: pl.DataFrame) -> None:
    ids = frame[ID]
    if not frame.height or ids.null_count() or ids.n_unique() != frame.height or (ids == "").any():
        raise ValueError("Expected unique nonempty customer IDs")


def customer_features(statements: pl.DataFrame) -> tuple[pl.DataFrame, int]:
    """日付順の明細だけを使い、顧客ごとに特徴を作る。"""
    if (
        not statements.height
        or statements[ID].null_count()
        or (statements[ID] == "").any()
        or statements[DATE].null_count()
    ):
        raise ValueError("Missing statement identity or date")
    if "target" in statements:
        raise ValueError("Outcome labels cannot enter statement features")
    initial = statements.height
    keys = [ID, DATE]
    if statements.select(keys).is_duplicated().any():
        statements = statements.unique()
        if statements.select(keys).is_duplicated().any():
            raise ValueError("Conflicting statements for one customer and date")
    numeric = [name for name in statements.columns if name not in (ID, DATE, *CATS)]
    categories = [name for name in CATS if name in statements]
    if not numeric or not categories:
        raise ValueError("Expected numeric and categorical statement columns")
    if statements.select(
        pl.any_horizontal(~pl.col(numeric).is_finite().fill_null(True)).any()
    ).item():
        raise ValueError("Nonfinite statement value")
    # グループ内の順序により最終行と直前の行を区別する。
    grouped = statements.sort(keys).group_by(ID)
    features = grouped.agg(
        pl.len().alias("history_length"),
        pl.col(DATE).last().alias("last_date"),
        pl.col(numeric).last().cast(pl.Float32).name.prefix("last_"),
        pl.col(categories).last().name.prefix("last_"),
        pl.col(numeric).mean().cast(pl.Float32).name.prefix("mean_"),
        (pl.col(numeric).last() - pl.col(numeric).shift(1).last())
        .cast(pl.Float32)
        .name.prefix("delta_"),
        pl.col(numeric).is_null().mean().cast(pl.Float32).name.prefix("missing_"),
    ).sort(ID)
    return features, initial - statements.height


def fixed_split(labels: pl.DataFrame) -> pl.DataFrame:
    require_ids(labels)
    frame = labels.sort(ID)
    y = frame["target"].to_numpy()
    if set(y) != {0, 1}:
        raise ValueError("Expected both binary target classes")
    development, _ = train_test_split(
        np.arange(len(y)), test_size=0.2, random_state=SEED, stratify=y
    )
    development.sort()

    folds = np.full(len(y), -1, dtype=np.int8)
    for fold, (_, valid) in enumerate(
        StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED).split(
            development, y[development]
        )
    ):
        folds[development[valid]] = fold
    split = frame.with_columns(pl.Series("fold", folds))
    if split.group_by("fold").agg(pl.col("target").n_unique()).filter(pl.col("target") != 2).height:
        raise ValueError("Each partition requires both classes")
    return split


def convert(csv_path: Path, parquet: Path) -> list[str]:
    with csv_path.open(encoding="utf-8", newline="") as stream:
        columns = next(csv.reader(stream))
    if (
        len(columns) != len(set(columns))
        or not {ID, DATE, *CATS} <= set(columns)
        or "target" in columns
    ):
        raise ValueError("Unexpected statement columns")
    schema = {
        name: (pl.String if name == ID or name in CATS else pl.Date if name == DATE else pl.Float64)
        for name in columns
    }
    pl.scan_csv(csv_path, schema=schema).sink_parquet(parquet, compression="zstd")
    if pl.read_parquet_schema(parquet) != schema:
        raise ValueError("Typed Parquet schema differs from CSV conversion")
    return columns


def profile(features: pl.DataFrame, duplicates: int) -> dict[str, object]:
    return {
        "customers": features.height,
        "duplicates_removed": duplicates,
        "history_length": features.group_by("history_length")
        .len()
        .sort("history_length")
        .to_dicts(),
        "last_date": features.group_by(pl.col("last_date").cast(pl.String))
        .len()
        .sort("last_date")
        .to_dicts(),
        "missing_last": features.select(
            [name for name in features.columns if name.startswith("last_")]
        )
        .null_count()
        .row(0, named=True),
    }


def prepare(raw: Path, output: Path) -> None:
    source = Path(__file__)
    generator = file_sha256(source)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fingerprints = {name: file_sha256(raw / name) for name in SIZES}
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        stage = Path(scratch) / "ready"
        stage.mkdir()
        root = Path(scratch)
        for name in ("sample_submission.csv", "train_labels.csv"):
            unpack(raw / name, root / name)
        labels = pl.read_csv(root / "train_labels.csv", schema={ID: pl.String, "target": pl.UInt8})
        partition = fixed_split(labels)
        sample = pl.read_csv(root / "sample_submission.csv", schema_overrides={ID: pl.String})
        if sample.columns != [ID, "prediction"]:
            raise ValueError("Unexpected sample submission columns")
        require_ids(sample)
        sample.select(ID).write_parquet(stage / "sample.parquet")

        schema: list[str] = []
        stats = {}
        for name, expected in (("train", labels), ("test", sample)):
            source_name = f"{name}_data.csv"
            csv_path, parquet = root / source_name, stage / f"{name}-statements.parquet"
            used = sum(path.stat().st_size for path in root.rglob("*") if path.is_file())
            if used + SIZES[source_name] + 12_000_000_000 > C_BUDGET:
                raise ValueError("Statement conversion exceeds C allocation")
            unpack(raw / source_name, csv_path)
            columns = convert(csv_path, parquet)
            if schema and columns != schema:
                raise ValueError("Train and test statement schemas differ")
            schema = columns
            csv_path.unlink()
            features, duplicates = customer_features(pl.read_parquet(parquet))
            if not features[ID].equals(expected[ID].sort()):
                raise ValueError(f"{name} statement customers differ from official IDs")
            if name == "test" and features.join(labels.select(ID), on=ID, how="semi").height:
                raise ValueError("Train and test customers overlap")
            stats[name] = profile(features, duplicates)
            features.write_parquet(stage / f"{name}.parquet")
            print(f"{name}: {features.height:,} customers", flush=True)
            del features
        partition.filter(pl.col("fold") >= 0).write_parquet(stage / "split.parquet")
        partition.filter(pl.col("fold") == -1).write_parquet(stage / "holdout.parquet")
        stats["splits"] = (
            partition.group_by("fold", "target").len().sort("fold", "target").to_dicts()
        )
        if {name: file_sha256(raw / name) for name in SIZES} != fingerprints:
            raise ValueError("Official inputs changed during preparation")
        manifest = {
            "official": fingerprints,
            "generator": generator,
            **preparation_versions(),
            "split_version": SPLIT,
            "audit": stats,
            "files": {path.name: file_sha256(path) for path in sorted(stage.glob("*.parquet"))},
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
        if generator != file_sha256(source):
            raise ValueError("Feature generator changed during preparation")
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--output", type=Path, default=COMP / "outputs/prepared")
    args = parser.parse_args()
    prepare(args.raw, args.output)
