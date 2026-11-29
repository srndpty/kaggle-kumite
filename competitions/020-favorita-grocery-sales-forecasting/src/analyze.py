"""検証済み OOF を窓・販促・予測日数・履歴量で比較する。"""

import argparse

import numpy as np
import polars as pl
from features import PAIR, VALID
from prepare import CACHE, COMP, verify_cache
from train import oof_scores, points

from kumite.runs import RunStore


def compare(base_id: str, other_id: str) -> None:
    verify_cache()
    store = RunStore(COMP)
    frames = tuple(pl.read_parquet(CACHE / f"{day}.parquet") for day in VALID)
    actual = pl.concat(frames)
    sales = actual["unit_sales"].to_numpy()
    losses = actual.select(*PAIR, "promo", "lead", "history_rows", "weight")
    for name, run_id in (("base", base_id), ("other", other_id)):
        oof = pl.read_parquet(store.artifact_path(run_id, "oof.parquet"))
        folds, overall = oof_scores(frames, oof)
        record = store.record(run_id)
        np.testing.assert_allclose(
            [*folds, overall], [*record.fold_scores, record.oof_score], rtol=0, atol=1e-12
        )
        pred = oof["prediction"].to_numpy()
        losses = losses.with_columns(
            oof["window"],
            pl.Series(name, points(sales, pred)) * pl.col("weight"),
            pl.Series(f"{name}_bias", np.log1p(pred) - np.log1p(sales)) * pl.col("weight"),
        )
    losses = losses.with_columns(
        pl.when(pl.col("lead") < 7)
        .then(1)
        .when(pl.col("lead") < 14)
        .then(2)
        .otherwise(3)
        .alias("lead_band"),
        pl.when(pl.col("history_rows") < 7)
        .then(1)
        .when(pl.col("history_rows") < 28)
        .then(2)
        .otherwise(3)
        .alias("history_band"),
    )
    for column in ("window", "promo", "lead_band", "history_band"):
        print(column, flush=True)
        by = (
            losses.group_by(column)
            .agg(
                pl.len().alias("rows"),
                *(
                    (pl.col(name).sum() / pl.col("weight").sum()).sqrt().alias(name)
                    for name in ("base", "other")
                ),
                *(
                    (pl.col(name).sum() / pl.col("weight").sum()).alias(name)
                    for name in ("base_bias", "other_bias")
                ),
            )
            .sort(column)
        )
        print(by.write_csv(), flush=True)
    groups = losses.group_by(*PAIR).agg(pl.col("base", "other", "weight").sum()).sort(PAIR)
    data = groups.select("base", "other", "weight").to_numpy()
    rng = np.random.default_rng(42)
    differences = []
    for _ in range(1000):
        base, other, weight = data[rng.integers(len(data), size=len(data))].sum(axis=0)
        differences.append(np.sqrt(other / weight) - np.sqrt(base / weight))
    low, high = np.quantile(differences, [0.025, 0.975])
    print(f"{other_id} - {base_id}, {len(data)} ペア, 95% CI [{low:.6f}, {high:.6f}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("other")
    args = parser.parse_args()
    compare(args.base, args.other)
