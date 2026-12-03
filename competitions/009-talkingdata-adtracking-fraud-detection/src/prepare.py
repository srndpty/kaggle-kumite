"""公式データを検証し、日別入力・学習行・過去限定特徴量を作る。"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path
from zipfile import ZipFile

import polars as pl

from kumite.provenance import file_sha256

COMP = Path(__file__).resolve().parents[1]
SIZES = {"train.csv": 7_537_649_302, "test.csv": 863_271_911, "sample_submission.csv": 195_584_072}
SEED = 42
DAY = 86400
CAP = 5_000_000
BUCKETS = 32
BASE = ["app", "device", "os", "channel", "hour", "minute"]
KEYS = {"ip": pl.UInt32, **dict.fromkeys(BASE[:4], pl.UInt16)}


def unpack(raw: Path, names: tuple[str, ...], output: Path) -> dict[str, str]:
    output.mkdir(parents=True, exist_ok=True)
    fingerprints = {}
    for name in names:
        original = raw / name
        fingerprint = file_sha256(original)
        with ZipFile(original) as archive:
            if archive.namelist() != [name] or archive.getinfo(name).file_size != SIZES[name]:
                raise ValueError(f"Unexpected archive inventory: {name}")
            with archive.open(name) as source, (output / name).open("xb") as target:
                shutil.copyfileobj(source, target, 1 << 20)
        if fingerprint != file_sha256(original):
            raise ValueError(f"Official input changed: {name}")
        fingerprints[name] = fingerprint
    return fingerprints


def read_clicks(path: Path, *, test: bool) -> pl.DataFrame:
    extra = {"click_id": pl.UInt32} if test else {"is_attributed": pl.UInt8}
    times = ["click_time"] if test else ["click_time", "attributed_time"]
    frame = pl.read_csv(
        path, schema_overrides={**KEYS, **extra, **dict.fromkeys(times, pl.String)}
    ).with_columns(pl.col(times).str.to_datetime("%Y-%m-%d %H:%M:%S"))
    return frame.with_columns(
        pl.col("click_time").dt.epoch("s").cast(pl.Int32).alias("t"),
        pl.col("click_time").dt.hour().alias("hour"),
        pl.col("click_time").dt.minute().alias("minute"),
    ).drop("click_time")


def label_rows(train: pl.DataFrame) -> pl.DataFrame:
    lag = pl.col("attributed_time").dt.epoch("s") - pl.col("t")
    return train.select(
        "row",
        "t",
        pl.col("is_attributed").alias("official"),
        ((lag >= 0) & (lag <= DAY)).fill_null(False).cast(pl.UInt8).alias("target"),
    )


def sample_fit(labels: pl.DataFrame, cutoff: int) -> pl.DataFrame:
    eligible = labels.filter(pl.col("t") <= cutoff - DAY)
    positive = eligible.filter(pl.col("target") == 1)
    negative = eligible.filter(pl.col("target") == 0)
    if not positive.height or not negative.height:
        raise ValueError("Training period requires both classes")
    chosen = negative
    if negative.height > CAP:
        chosen = (
            negative.with_columns(pl.col("row").hash(seed=SEED).alias("draw"))
            .bottom_k(CAP, by=["draw", "row"])
            .drop("draw")
        )
    return pl.concat(
        [
            positive.with_columns(pl.lit(1.0).alias("weight")),
            chosen.with_columns(pl.lit(negative.height / chosen.height).alias("weight")),
        ]
    ).sort("row")


def intervals(last: int) -> list[tuple[int, int]]:
    return [
        (last - DAY + 9 * 3600, last - DAY + 11 * 3600),
        (last + 4 * 3600, last + 6 * 3600),
        (last + 13 * 3600, last + 15 * 3600),
    ]


def history(clicks: pl.DataFrame) -> pl.DataFrame:
    """各秒の集約を先に作り、同じ秒のすべての行に同じ過去を結合する。"""
    per_ip = (
        clicks.group_by("ip", "t")
        .len()
        .sort("t")
        .with_columns(
            pl.col("len").cum_sum().over("ip").alias("inclusive"),
            (pl.col("t") - pl.col("t").shift(1).over("ip")).alias("gap"),
        )
    )
    recent = (
        per_ip.with_columns((pl.col("t") - 3600).alias("start"))
        .join_asof(
            per_ip.select("ip", "t", pl.col("inclusive").alias("older")),
            left_on="start",
            right_on="t",
            by="ip",
            allow_exact_matches=False,
            check_sortedness=False,
        )
        .with_columns(
            (pl.col("inclusive") - pl.col("len")).alias("ip_count"),
            (pl.col("inclusive") - pl.col("len") - pl.col("older").fill_null(0)).alias("ip_hour"),
        )
    )
    per_app = (
        clicks.group_by("ip", "app", "t")
        .len()
        .sort("t")
        .with_columns(
            (pl.col("len").cum_sum().over("ip", "app") - pl.col("len")).alias("ip_app_count")
        )
    )
    return clicks.join(
        recent.select("ip", "t", "ip_count", "ip_hour", "gap"), on=["ip", "t"], validate="m:1"
    ).join(per_app.select("ip", "app", "t", "ip_app_count"), on=["ip", "app", "t"], validate="m:1")


def prepare(raw: Path, output: Path) -> None:
    generator_path = Path(__file__)
    generator = file_sha256(generator_path)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        temp = Path(temp)
        ready = temp / "ready"
        ready.mkdir()
        csv = temp / "csv"
        originals = unpack(raw, tuple(SIZES), csv)
        train = read_clicks(csv / "train.csv", test=False).with_row_index("row")
        test = read_clicks(csv / "test.csv", test=True).with_row_index("row", offset=train.height)
        sample = pl.read_csv(
            csv / "sample_submission.csv", schema_overrides={"click_id": pl.UInt32}
        )
        first, last, test_start = train["t"].min(), train["t"].max(), test["t"].min()
        if (
            not isinstance(first, int)
            or not isinstance(last, int)
            or not isinstance(test_start, int)
        ):
            raise ValueError("Official inputs require nonempty integer epoch timestamps")
        if not (
            test["click_id"].n_unique() == test.height == sample.height
            and sample["click_id"].sort().equals(test["click_id"].sort())
            and test_start > last
        ):
            raise ValueError("Official test IDs or time ordering differ")
        ranges = intervals(last // DAY * DAY)
        test_hours = set(test["hour"].unique())
        audit: dict[str, object] = {"train_range": [first, last], "test_start": test_start}
        lag = pl.col("attributed_time").dt.epoch("s") - pl.col("t")
        labels = label_rows(train)
        invalid = train.select(
            ((pl.col("is_attributed") == 1) != pl.col("attributed_time").is_not_null()).any(),
            (lag < 0).any().alias("negative_lag"),
        ).row(0)
        if any(invalid):
            raise ValueError("Invalid official label or attribution timestamp")
        audit["hours"] = (
            train.group_by("hour")
            .agg(pl.len().alias("n"), pl.col("is_attributed").sum())
            .sort("hour")
            .to_dicts()
        )
        audit["test_hours"] = sorted(test_hours)
        audit["delays"] = (
            train.filter(pl.col("is_attributed") == 1)
            .select(
                lag.min().alias("min"),
                lag.median().alias("median"),
                lag.max().alias("max"),
                (lag > DAY).sum().alias("after_24h"),
            )
            .row(0, named=True)
        )
        for k, (lo, hi) in enumerate(ranges):
            valid = labels.filter((pl.col("t") >= lo) & (pl.col("t") < hi))
            if not (
                first <= lo - DAY <= hi - 1 <= last
                and valid["official"].n_unique() == 2
                and set(range(lo % DAY // 3600, hi % DAY // 3600)) <= test_hours
                and valid["t"].min() == lo
                and valid["t"].max() == hi - 1
            ):
                raise ValueError(f"Invalid validation window {lo}–{hi}; test hours {test_hours}")
            valid.write_parquet(ready / f"valid-{k}.parquet")
            fitted = sample_fit(labels, lo)
            fitted.select("row", "target", "weight").write_parquet(ready / f"fit-{k}.parquet")
            audit[f"window_{k}"] = {"rows": valid.height, "fit": fitted.height}
        sample_fit(labels, test_start).select("row", "target", "weight").write_parquet(
            ready / "fit-test.parquet"
        )
        sample.select("click_id").write_parquet(ready / "sample.parquet")
        test.select("row", "click_id").write_parquet(ready / "test-ids.parquet")
        columns = ["row", "t", "ip", *BASE]
        clicks = pl.concat([train.select(columns), test.select(columns)])
        del train, test, labels
        for day, frame in (
            clicks.with_columns((pl.col("t") // DAY).alias("day"))
            .partition_by("day", as_dict=True, include_key=False)
            .items()
        ):
            frame.write_parquet(ready / f"day-{day[0]}.parquet")
        audit["same_second_extra_rows"] = (
            clicks.height - clicks.select(pl.col("t").n_unique()).item()
        )
        audit["same_ip_second_extra_rows"] = (
            clicks.height - clicks.select(pl.struct("ip", "t").n_unique()).item()
        )
        # 学習・検証・提出で必要な行だけを特徴量キャッシュへ公開する。
        required = pl.concat(
            [pl.read_parquet(path, columns=["row"]) for path in ready.glob("fit-*.parquet")]
            + [pl.read_parquet(path, columns=["row"]) for path in ready.glob("valid-*.parquet")]
            + [pl.read_parquet(ready / "test-ids.parquet", columns=["row"])]
        ).unique()
        partitions = clicks.with_columns(
            (pl.col("ip").hash(seed=SEED) % BUCKETS).cast(pl.UInt8).alias("bucket")
        ).partition_by("bucket", as_dict=True, include_key=False)
        del clicks
        for (part,), partition in partitions.items():
            features = history(partition).join(required, on="row", how="semi")
            features.drop("ip", "t").sort("row").write_parquet(ready / f"features-{part}.parquet")
            print(f"Cache partition {part}: {features.height:,} rows", flush=True)
        manifest = {
            "official": originals,
            "files": {path.name: file_sha256(path) for path in sorted(ready.glob("*.parquet"))},
            "generator": generator,
            "polars": pl.__version__,
            "ranges": ranges,
            "audit": audit,
        }
        (ready / "manifest.json").write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
        if file_sha256(generator_path) != generator:
            raise ValueError("Feature generator changed during preparation")
        ready.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--output", type=Path, default=COMP / "outputs" / "prepared")
    args = parser.parse_args()
    prepare(args.raw, args.output)
