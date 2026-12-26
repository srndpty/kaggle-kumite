"""学習を伴わない全量監査。python src/eda.py で固定値を照合する。"""

import json

import numpy as np
import polars as pl
from design import (
    KEYS,
    ORIGINS,
    PAIR,
    ROOT,
    TARGET,
    TEST_ORIGIN,
    WEEK,
    identity,
    read_rows,
    split_hash,
)

from kumite.provenance import file_sha256


def sorted_unique(values: np.ndarray) -> np.ndarray:
    """大きなハッシュ表を作らず、ソート後に隣接重複を除く。"""
    ordered = np.sort(values)
    return ordered[np.r_[True, ordered[1:] != ordered[:-1]]]


def check_sample(sample: pl.DataFrame, test: pl.DataFrame) -> None:
    if (
        sample.columns != ["id", TARGET]
        or sample["id"].n_unique() != len(test)
        or not sample["id"].equals(test["id"])
        or sample[TARGET].null_count()
        or sample[TARGET].unique().to_list() != [7]
        or sorted(test[WEEK].unique()) != [10, 11]
    ):
        raise ValueError("公式サンプルとテストの不一致")


def audit() -> dict[str, object]:
    inputs = {
        name: file_sha256(ROOT / "data" / name)
        for name in ("train.csv", "test.csv", "sample_submission.csv")
    }
    train = read_rows()
    test = read_rows(True)
    check_sample(pl.read_csv(ROOT / "data/sample_submission.csv"), test)
    digest = split_hash(train[WEEK].to_numpy())
    stats = []
    history = np.array([], dtype=np.uint64)
    pending = []
    for week in range(3, 12):
        rows = (train if week <= TEST_ORIGIN else test).filter(pl.col(WEEK) == week)
        # UInt32 の 2 列を衝突なく 64 bit に格納する。
        keys = (rows[PAIR[0]].to_numpy().astype(np.uint64) << 32) | rows[PAIR[1]].to_numpy()
        unique = sorted_unique(keys)
        item: dict[str, object] = {
            "week": week,
            "rows": len(rows),
            "repeat_pair_rows": len(rows) - len(unique),
            "duplicate_key_rows": len(rows) - rows.n_unique(subset=KEYS),
        }
        if week <= TEST_ORIGIN:
            y = rows[TARGET].to_numpy()
            item.update(
                zero=int((y == 0).sum()), p50_p99_max=np.percentile(y, [50, 99, 100]).tolist()
            )
        if week > ORIGINS[0]:
            item.update(
                new_pair=int(
                    (
                        history[np.searchsorted(history, keys).clip(max=len(history) - 1)] != keys
                    ).sum()
                ),
                new_customer=int(
                    (~np.isin(rows[PAIR[0]].to_numpy(), (history >> 32).astype(np.uint32))).sum()
                ),
                new_product=int(
                    (~np.isin(rows[PAIR[1]].to_numpy(), history.astype(np.uint32))).sum()
                ),
            )
        pending.append(unique)
        if week in (*ORIGINS, TEST_ORIGIN):
            history = sorted_unique(np.concatenate([history, *pending]))
            pending.clear()
        stats.append(item)
        print(item, flush=True)
    return {
        "inputs": inputs,
        "split_sha256": digest,
        "weeks": stats,
        "train_identity": identity(train),
        "test_identity": identity(test),
    }


if __name__ == "__main__":
    path = ROOT / "weekly-audit.json"
    result = audit()
    if path.exists():
        if result != json.loads(path.read_text(encoding="utf-8")):
            raise ValueError("固定した監査結果と不一致")
    else:
        with path.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
