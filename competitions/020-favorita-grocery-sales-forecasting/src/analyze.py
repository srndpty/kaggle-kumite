"""検証済み OOF を窓・販促・予測日数・履歴量で比較する。"""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from features import KEY, PAIR, TEST
from prepare import CACHE, COMP, STAMPS, verify_cache
from train import assessor, points, validation_frames

from kumite.quality_gates import verify_cv_run, verify_export
from kumite.runs import RunStore


def compare(base_id: str, other_id: str, historical: bool) -> None:
    snapshot = verify_cache(CACHE, historical=True) if historical else verify_cache()
    store = RunStore(COMP)
    frames = validation_frames(snapshot)
    assess = assessor(snapshot, frames, historical=historical)
    actual = pl.concat(frames)
    sales = actual["unit_sales"].to_numpy()
    losses = actual.select(*PAIR, "lead", "history_rows", "weight")
    if historical:
        losses = losses.with_columns(actual["promo"])
    for name, run_id in (("base", base_id), ("other", other_id)):
        verify_cv_run(store, run_id, assess)
        oof = pl.read_parquet(store.artifact_path(run_id, "oof.parquet"))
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
    for column in ("window", "lead_band", "history_band", *(("promo",) if historical else ())):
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


def corrective(output: Path) -> None:
    """事後の是正評価。運用用の選定・export 記録とは別に保存する。"""
    old = verify_cache(CACHE, historical=True)
    new = verify_cache()
    for name in ("history", "sample_submission", *map(str, (*STAMPS, TEST))):
        before = pl.read_parquet(old.path / f"{name}.parquet")
        after = pl.read_parquet(new.path / f"{name}.parquet")
        if set(before.columns) - {"promo"} != set(after.columns) or not before.select(
            after.columns
        ).equals(after):
            raise ValueError(f"是正前後の合法な入力が一致しません: {name}")
    store = RunStore(COMP)
    assess = assessor(old, validation_frames(old), historical=True)
    candidates = ("E00-final", "E02-final", "E03-final", "E04-final")
    records = [verify_cv_run(store, run_id, assess) for run_id in candidates]
    tolerance = 0.001
    best = min(record.oof_score for record in records)
    winner = next(record.run_id for record in records if record.oof_score <= best + tolerance)
    evidence = {
        "kind": "retrospective-cv-only",
        "historical_selection": "selection-final.json",
        "excluded": {"E01-final": "future-sales-record-presence"},
        "historical_manifest": old.identity,
        "corrected_manifest": new.identity,
        "order": candidates,
        "tolerance": tolerance,
        "scores": {record.run_id: record.oof_score for record in records},
        "cv_evidence": {record.run_id: record.artifacts["cv_evidence.json"] for record in records},
        "winner": winner,
    }
    with output.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(evidence, indent=2) + "\n")


def submissions() -> None:
    store = RunStore(COMP / "outputs" / "exports")
    snapshot = verify_cache()
    test_name = str(TEST)
    test = pl.read_parquet(snapshot.path / f"{test_name}.parquet")
    raw = pl.read_csv(
        COMP / "data" / "raw" / "test.csv", schema_overrides={"onpromotion": pl.Boolean}
    )
    if not raw["id"].equals(test["id"]):
        raise ValueError("提出対象が一致しません")
    frame = test.select("id", *KEY, "history_rows", "mean28", "weight").with_columns(
        raw["onpromotion"]
    )
    for name in ("baseline", "final"):
        run_id = f"favorita-{name}-v1"
        record = verify_export(store, run_id)
        print(run_id, record.artifacts["submission.csv"], record.artifacts["submission.zip"])
        result = pl.read_csv(store.artifact_path(run_id, "submission.csv"))
        if not result["id"].equals(frame["id"]):
            raise ValueError("提出 ID が一致しません")
        frame = frame.with_columns(result["unit_sales"].alias(name))
    frame = frame.with_columns(
        (pl.col("final").log1p() - pl.col("baseline").log1p()).alias("delta"),
        (pl.col("history_rows") == 0).alias("cold"),
        pl.when(pl.col("mean28") == 0)
        .then(0)
        .when(pl.col("mean28") < 0.25)
        .then(1)
        .otherwise(2)
        .alias("past_sales"),
        pl.lit("all").alias("all"),
    )
    stats = [
        stat.alias(f"{name}_{label}")
        for name in ("baseline", "final")
        for label, stat in (
            ("mean", pl.col(name).mean()),
            ("sum", pl.col(name).sum()),
            ("median", pl.col(name).median()),
            ("p10", pl.col(name).quantile(0.1)),
            ("p90", pl.col(name).quantile(0.9)),
            ("zero", (pl.col(name) == 0).mean()),
            ("lt01", (pl.col(name) < 0.1).mean()),
        )
    ]
    for group in ("all", "onpromotion", "cold", "past_sales", "weight"):
        print(
            frame.group_by(group)
            .agg(
                pl.len(),
                *stats,
                pl.col("delta").mean().alias("delta_mean"),
                pl.col("delta").quantile(0.1).alias("delta_p10"),
                pl.col("delta").median().alias("delta_median"),
                pl.col("delta").quantile(0.9).alias("delta_p90"),
            )
            .sort(group)
            .write_csv()
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    oof = subparsers.add_parser("oof")
    oof.add_argument("base")
    oof.add_argument("other")
    oof.add_argument("--historical", action="store_true")
    correction = subparsers.add_parser("corrective")
    correction.add_argument("output", type=Path)
    subparsers.add_parser("submissions")
    args = parser.parse_args()
    if args.action == "oof":
        compare(args.base, args.other, args.historical)
    elif args.action == "corrective":
        corrective(args.output)
    else:
        submissions()
