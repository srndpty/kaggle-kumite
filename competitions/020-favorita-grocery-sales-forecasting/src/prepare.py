"""公式 CSV を確認し、固定起点の Parquet を作る。"""

import json
from dataclasses import dataclass
from datetime import timedelta
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import polars as pl
from features import KEY, PAIR, TEST, VALID, attach_labels, build_window, training_starts

from kumite.provenance import file_sha256

COMP = Path(__file__).resolve().parents[1]
RAW = COMP / "data" / "raw"
CACHE = COMP / "data" / "prepared"
STAMPS = sorted({*VALID, *training_starts(TEST), *training_starts(VALID[0])})
FILES = ("train", "test", "items", "stores", "sample_submission")
FIRST = training_starts(VALID[0])[0] - timedelta(days=90)


def inputs() -> dict[str, str]:
    return {
        **{name: file_sha256(RAW / f"{name}.csv") for name in FILES},
        **{
            name: file_sha256(Path(__file__).with_name(name))
            for name in ("prepare.py", "features.py")
        },
    }


@dataclass(frozen=True)
class Snapshot:
    path: Path
    identity: str
    hashes: dict[str, str]


def verify_cache(path: Path | None = None, *, historical: bool = False) -> Snapshot:
    if path is None:
        generation = (CACHE / "current").read_text(encoding="ascii").strip()
        if len(generation) != 32 or any(c not in "0123456789abcdef" for c in generation):
            raise ValueError("不正なキャッシュ世代です")
        path = CACHE / generation
    raw = (path / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    identity = inputs()
    if historical:
        identity = {name: identity[name] for name in FILES}
        recorded = {name: manifest["inputs"][name] for name in FILES}
    else:
        recorded = manifest["inputs"]
    if recorded != identity:
        raise ValueError("入力 CSV または前処理が変更されています")
    expected = {"history", "sample_submission", str(TEST), *(str(day) for day in STAMPS)}
    if set(manifest["cache"]) != expected:
        raise ValueError("キャッシュ一覧が一致しません")
    for name, checksum in manifest["cache"].items():
        if file_sha256(path / f"{name}.parquet") != checksum:
            raise ValueError(f"キャッシュが変更されています: {name}")
    return Snapshot(path, sha256(raw).hexdigest(), manifest["cache"])


def unique(frame: pl.DataFrame, *keys: str) -> None:
    if frame.select(*keys).n_unique() != frame.height:
        raise ValueError(f"キーが重複しています: {keys}")


def sales_schema() -> dict[str, pl.DataType]:
    return {
        "id": pl.Int64(),
        "date": pl.Date(),
        "store_nbr": pl.Int32(),
        "item_nbr": pl.Int32(),
        "unit_sales": pl.Float32(),
        "onpromotion": pl.Boolean(),
    }


def prepare(path: Path) -> None:
    identity = inputs()
    (
        pl.scan_csv(RAW / "train.csv", schema_overrides=sales_schema())
        .filter(pl.col("date") >= FIRST)
        .select(*KEY, "unit_sales", "onpromotion")
        .sink_parquet(path / "history.parquet")
    )
    sales = pl.read_parquet(path / "history.parquet")
    test_schema = sales_schema()
    del test_schema["unit_sales"]
    test = pl.read_csv(RAW / "test.csv", schema_overrides=test_schema)
    items = pl.read_csv(
        RAW / "items.csv",
        schema_overrides={"item_nbr": pl.Int32, "class": pl.Int32, "perishable": pl.Int8},
    )
    stores = pl.read_csv(
        RAW / "stores.csv", schema_overrides={"store_nbr": pl.Int32, "cluster": pl.Int32}
    ).select("store_nbr", "cluster")
    sample = pl.read_csv(RAW / "sample_submission.csv")
    for frame, keys in (
        (sales, KEY),
        (test, KEY),
        (test, ("id",)),
        (items, ("item_nbr",)),
        (stores, ("store_nbr",)),
        (sample, ("id",)),
    ):
        unique(frame, *keys)
    if (
        sales["date"].max() != TEST - timedelta(days=1)
        or test["date"].min() != TEST
        or test["date"].max() != TEST + timedelta(days=15)
        or sample.columns != ["id", "unit_sales"]
        or not sample["id"].equals(test["id"])
    ):
        raise ValueError("公式期間または提出 ID・順序が一致しません")
    sample.select("id").write_parquet(path / "sample_submission.parquet")
    eda: dict[str, object] = {}
    sales_2017 = sales.filter(pl.col("date").dt.year() == 2017)
    for name, frame in (("train_2017", sales_2017), ("test", test)):
        eda[name] = {
            "rows": frame.height,
            "missing_promo": frame["onpromotion"].null_count(),
            "missing_item": frame.join(items, on="item_nbr", how="anti").height,
        }
    eda["returns_2017"] = sales_2017.filter(pl.col("unit_sales") < 0).height
    for origin in (*STAMPS, TEST):
        frame = build_window(sales, items, stores, origin, test if origin == TEST else None)
        if origin != TEST:
            frame = attach_labels(frame, sales, origin)
        print(origin, frame.height, flush=True)
        frame.write_parquet(path / f"{origin}.parquet")
        if origin in (*VALID, TEST):
            eda[str(origin)] = {
                "rows": frame.height,
                "pairs": frame.select(*PAIR).n_unique(),
                "new_pairs": frame.filter(pl.col("history_rows") == 0).select(*PAIR).n_unique(),
            }
    if identity != inputs():
        raise ValueError("処理中に入力が変更されました")
    result = {
        "inputs": identity,
        "cache": {
            name: file_sha256(path / f"{name}.parquet")
            for name in ("history", "sample_submission", *map(str, (*STAMPS, TEST)))
        },
    }
    (path / "manifest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (path / "eda.json").write_text(json.dumps(eda, indent=2), encoding="utf-8")


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    generation = uuid4().hex
    with TemporaryDirectory(dir=CACHE) as staging:
        temporary = Path(staging)
        payload = temporary / "payload"
        payload.mkdir()
        prepare(payload)
        payload.rename(CACHE / generation)
        pointer = temporary / "current"
        pointer.write_text(generation + "\n", encoding="ascii")
        pointer.replace(CACHE / "current")


if __name__ == "__main__":
    main()
