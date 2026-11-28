"""月末を境に取引履歴を切り、公式会員集合へ結合する。"""

from datetime import date, timedelta
from pathlib import Path

import polars as pl

ID = "msno"
TARGET = "is_churn"
DATE = "transaction_date"
EXPIRE = "membership_expire_date"
BASE = (
    "payment_plan_days",
    "plan_list_price",
    "actual_amount_paid",
    "is_auto_renew",
    "is_cancel",
    "days_since_transaction",
    "days_to_expiry",
)
BLOCKS = {
    "E00": (),
    "E01": ("total_count", "cancel_rate", "mean_paid"),
    "E02": tuple(f"{name}_{days}" for days in (30, 90) for name in ("count", "cancel", "paid")),
    "E03": ("transaction_gap", "expiry_change", "auto_renew_change"),
    "E04": ("days_since_cancel",),
}
RAW = (ID, DATE, EXPIRE, "payment_method_id", *BASE[:5])
TABLES = (
    "train.csv",
    "data/churn_comp_refresh/train_v2.csv",
    "data/churn_comp_refresh/sample_submission_v2.csv",
    "transactions.csv",
    "data/churn_comp_refresh/transactions_v2.csv",
)
CUTOFFS = (date(2017, 2, 1), date(2017, 3, 1), date(2017, 4, 1))


def scan_transactions(path: Path) -> pl.LazyFrame:
    return pl.scan_csv(path, schema_overrides={DATE: pl.String, EXPIRE: pl.String}).select(*RAW)


def read_cohort(path: Path, *, labeled: bool) -> pl.DataFrame:
    cohort = pl.read_csv(path, schema_overrides={ID: pl.String})
    if (
        cohort.columns != [ID, TARGET]
        or cohort.is_empty()
        or (cohort[ID].null_count() or cohort[ID].n_unique() != cohort.height)
    ):
        raise ValueError(f"会員集合の形式が不正です: {path}")
    if labeled and (cohort[TARGET].null_count() or not cohort[TARGET].is_in([0, 1]).all()):
        raise ValueError(f"解約ラベルが不正です: {path}")
    return cohort


def make_snapshot(cohort: pl.DataFrame, history: pl.LazyFrame, cutoff: date) -> pl.DataFrame:
    transactions = (
        history.with_row_index("_raw_order")
        .with_columns(pl.col(DATE, EXPIRE).str.to_date("%Y%m%d"))
        .filter(pl.col(DATE) < cutoff)
        .join(cohort.select(ID).lazy(), on=ID, how="semi")
        .sort(DATE, "_raw_order")
    )
    elapsed = (pl.lit(cutoff) - pl.col(DATE).last()).dt.total_days()
    expiry = (pl.col(EXPIRE).last() - pl.lit(cutoff)).dt.total_days()
    recent = []
    for days in (30, 90):
        eligible = pl.col(DATE) >= cutoff - timedelta(days=days)
        recent.extend(
            [
                eligible.sum().alias(f"count_{days}"),
                pl.col("is_cancel").filter(eligible).sum().alias(f"cancel_{days}"),
                pl.col("actual_amount_paid").filter(eligible).mean().alias(f"paid_{days}"),
            ]
        )
    summary = transactions.group_by(ID).agg(
        pl.col(*BASE[:5]).last(),
        elapsed.alias("days_since_transaction"),
        expiry.alias("days_to_expiry"),
        pl.len().alias("total_count"),
        pl.col("is_cancel").mean().alias("cancel_rate"),
        pl.col("is_cancel").sum().alias("_cancel_rows"),
        (pl.len() - pl.col(DATE).n_unique()).alias("_same_day_extra"),
        pl.col("actual_amount_paid").mean().alias("mean_paid"),
        *recent,
        pl.col(DATE).diff().last().dt.total_days().alias("transaction_gap"),
        pl.col(EXPIRE).diff().last().dt.total_days().alias("expiry_change"),
        pl.col("is_auto_renew").diff().last().abs().alias("auto_renew_change"),
        (pl.lit(cutoff) - pl.col(DATE).filter(pl.col("is_cancel") == 1).last())
        .dt.total_days()
        .alias("days_since_cancel"),
    )
    return cohort.lazy().join(summary, on=ID, how="left", maintain_order="left").collect()
