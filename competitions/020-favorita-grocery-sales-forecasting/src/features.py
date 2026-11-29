"""固定起点の販売予測に使う行集合と特徴量。"""

from datetime import date, timedelta

import polars as pl

PAIR = ("store_nbr", "item_nbr")
KEY = ("date", *PAIR)
HORIZON = timedelta(days=16)
VALID = (date(2017, 6, 29), date(2017, 7, 15), date(2017, 7, 31))
TEST = date(2017, 8, 16)
BASE = (*PAIR, "class", "cluster", "lead", "weekday", "mean7", "mean28")
BLOCKS = {
    "E00": (),
    "E02": ("promo_days", "known_days"),
    "E03": ("family_sales",),
}
CATEGORIES = (*PAIR, "class", "cluster", "weekday")
ZERO = ("mean7", "mean28", "promo_days", "known_days", "family_sales", "history_rows")


def training_starts(origin: date) -> tuple[date, ...]:
    starts = tuple(origin - HORIZON * i for i in range(8, 0, -1))
    check_training_starts(origin, starts)
    return starts


def check_training_starts(origin: date, starts: tuple[date, ...]) -> None:
    if any(start + HORIZON > origin for start in starts):
        raise ValueError("学習ラベルが予測起点を越えます")


def attach_labels(features: pl.DataFrame, observations: pl.DataFrame, origin: date) -> pl.DataFrame:
    actual = observations.filter(
        pl.col("date").is_between(origin, origin + HORIZON, closed="left")
    ).select(*KEY, pl.col("unit_sales").clip(lower_bound=0))
    return features.join(
        actual, on=KEY, how="left", validate="1:1", maintain_order="left"
    ).with_columns(pl.col("unit_sales").fill_null(0))


def build_window(
    observations: pl.DataFrame,
    items: pl.DataFrame,
    stores: pl.DataFrame,
    origin: date,
    query: pl.DataFrame | None = None,
) -> pl.DataFrame:
    history = observations.filter(
        pl.col("date").is_between(origin - timedelta(days=90), origin, closed="left")
    )
    recent = pl.col("date") >= origin - timedelta(days=28)
    sale = pl.col("unit_sales").clip(lower_bound=0)
    log_sale = sale.log1p()
    history_pairs = history.group_by(*PAIR).agg(
        log_sale.filter(pl.col("date") >= origin - timedelta(days=7))
        .sum()
        .truediv(7)
        .alias("mean7"),
        (log_sale.filter(recent).sum() / 28).alias("mean28"),
        pl.col("onpromotion").filter(recent).sum().alias("promo_days"),
        pl.col("onpromotion").filter(recent).count().alias("known_days"),
        pl.len().alias("history_rows"),
    )
    family = (
        history.filter(recent)
        .join(items.select("item_nbr", "family"), on="item_nbr", validate="m:1")
        .group_by("store_nbr", "family")
        .agg((sale.sum() / 28).alias("family_sales"))
    )
    if query is None:
        dates = pl.DataFrame(
            {"date": pl.date_range(origin, origin + HORIZON, closed="left", eager=True)}
        )
        query = history_pairs.select(*PAIR).join(dates, how="cross").sort(KEY)
    else:
        query = query.select("id", *KEY) if "id" in query.columns else query.select(*KEY)
    return (
        query.join(history_pairs, on=PAIR, how="left", validate="m:1", maintain_order="left")
        .join(items, on="item_nbr", how="left", validate="m:1", maintain_order="left")
        .join(stores, on="store_nbr", how="left", validate="m:1", maintain_order="left")
        .join(family, on=["store_nbr", "family"], how="left", maintain_order="left")
        .with_columns(
            pl.col(*ZERO).fill_null(0),
            (pl.col("date") - origin).dt.total_days().cast(pl.UInt8).alias("lead"),
            pl.col("date").dt.weekday().alias("weekday"),
            pl.when(pl.col("perishable") == 1).then(1.25).otherwise(1.0).alias("weight"),
        )
        .drop("family", "perishable")
    )
