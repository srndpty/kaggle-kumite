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
    "E01": ("promo",),
    "E02": ("promo_days", "known_days"),
    "E03": ("family_sales",),
}
CATEGORIES = (*PAIR, "class", "cluster", "weekday", "promo")
ZERO = ("mean7", "mean28", "promo_days", "known_days", "family_sales", "history_rows")


def training_starts(origin: date) -> tuple[date, ...]:
    return tuple(origin - HORIZON * i for i in range(8, 0, -1))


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
        actual = observations.filter(
            pl.col("date").is_between(origin, origin + HORIZON, closed="left")
        )
        query = (
            history_pairs.select(*PAIR)
            .join(dates, how="cross")
            .join(actual, on=KEY, how="left", validate="1:1")
            .sort(KEY)
            .with_columns(sale.fill_null(0))
        )
    return (
        query.join(history_pairs, on=PAIR, how="left", validate="m:1", maintain_order="left")
        .join(items, on="item_nbr", how="left", validate="m:1", maintain_order="left")
        .join(stores, on="store_nbr", how="left", validate="m:1", maintain_order="left")
        .join(family, on=["store_nbr", "family"], how="left", maintain_order="left")
        .with_columns(
            pl.col(*ZERO).fill_null(0),
            (pl.col("date") - origin).dt.total_days().cast(pl.UInt8).alias("lead"),
            pl.col("date").dt.weekday().alias("weekday"),
            pl.col("onpromotion").cast(pl.Int8).fill_null(2).alias("promo"),
            pl.when(pl.col("perishable") == 1).then(1.25).otherwise(1.0).alias("weight"),
        )
        .drop("onpromotion", "family", "perishable")
    )
