"""保存 OOF を再採点し、患者連結成分単位のペア bootstrap を行う。"""

import argparse

import numpy as np
import polars as pl
from prepare import COMP, SEED, current
from spectrogram import VOTES, kl_rows, targets
from train import assessor

from kumite.quality_gates import verify_cv_run
from kumite.runs import RunStore


def compare(baseline: str, candidate: str) -> None:
    _, identity, rows = current()
    compare_snapshot(baseline, candidate, identity, rows)


def compare_snapshot(baseline: str, candidate: str, identity: str, rows: pl.DataFrame) -> None:
    assess = assessor(rows, identity)
    store = RunStore(COMP)
    labels, totals = targets(rows.select(*VOTES).to_numpy())
    entropy = -(labels * np.log(np.where(labels > 0, labels, 1))).sum(axis=1)
    losses = {}
    for name, run_id in (("baseline", baseline), ("candidate", candidate)):
        verify_cv_run(store, run_id, assess)
        pred = pl.read_parquet(store.artifact_path(run_id, "oof.parquet"))
        losses[name] = kl_rows(labels, pred.select(*VOTES).to_numpy())
    table = (
        rows.select("group")
        .with_columns(
            pl.Series("votes", np.digitize(totals, (4, 10))),
            pl.Series("entropy", np.digitize(entropy, (1e-12, 0.5))),
            pl.Series("majority", labels.argmax(axis=1)),
            *(pl.Series(name, loss) for name, loss in losses.items()),
        )
        .with_columns((pl.col("candidate") - pl.col("baseline")).alias("difference"))
    )
    for columns in (("votes",), ("entropy",), ("majority",), ("votes", "entropy")):
        print(
            table.group_by(*columns)
            .agg(pl.len(), pl.col("baseline", "candidate", "difference").mean())
            .sort(*columns)
            .write_csv()
        )
    blocks = (
        table.group_by("group")
        .agg(pl.col("difference").sum(), pl.len())
        .sort("group")
        .select("difference", "len")
        .to_numpy()
    )
    rng = np.random.default_rng(SEED)
    differences = []
    for _ in range(2000):
        total_difference, n = blocks[rng.integers(len(blocks), size=len(blocks))].sum(axis=0)
        differences.append(total_difference / n)
    low, high = np.quantile(differences, (0.025, 0.975))
    print(candidate, "-", baseline, float(table["difference"].to_numpy().mean()), low, high)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    args = parser.parse_args()
    compare(args.baseline, args.candidate)
