"""P1 の集計。`python eda.py --write <ID>` / `--audit <ID>`。"""

from __future__ import annotations

from typing import Any

import numpy as np
from data import load_dataset
from report_io import run_report
from structure import Structure, on_cent_rows, recover_structure
from target_link import fit_target_location, recover_targets

QUANTILES = (0.0, 0.25, 0.5, 0.75, 0.99, 1.0)


def quantiles(v: np.ndarray) -> dict[str, float]:
    return {str(q): round(float(np.quantile(v, q)), 4) for q in QUANTILES}


def describe_rows(x: np.ndarray) -> dict[str, Any]:
    return {
        "rows": len(x),
        "zero_rate": round(float((x == 0).mean()), 6),
        "nonzero_per_row": quantiles((x != 0).sum(axis=1)),
        "constant_columns": int((x == x[0]).all(axis=0).sum()),
        "rows_all_values_within_2_decimals": int(on_cent_rows(x).sum()),
    }


def describe_chains(s: Structure, part: slice) -> dict[str, Any]:
    size = np.bincount(s.chain)
    chain = s.chain[part]
    linked = size[chain] > 1
    return {
        "linked_rows": int(linked.sum()),
        "linked_rate": round(float(linked.mean()), 4),
        "chains": len(np.unique(chain[linked])),
        "chain_size": quantiles(size[np.unique(chain[linked])]),
    }


def compute() -> dict[str, Any]:
    data = load_dataset()
    x, n = data.all_features(), data.n_train
    parts = {"train": slice(0, n), "test": slice(n, len(x))}
    s = recover_structure(x)
    location = fit_target_location(x, s, np.arange(n), data.y)
    value = recover_targets(x, s, location)
    known = ~np.isnan(value)
    y_known = data.y[known[:n]]
    in_train = s.links[:, :2] < n
    cent = on_cent_rows(x)

    # 対照: 各列の値の分布を保ったまま行の対応だけを壊す
    shuffled = np.random.default_rng(0).permuted(x[cent], axis=0)
    null = recover_structure(shuffled)

    _, column_first = np.unique(data.train_x, axis=1, return_index=True)
    log_y = np.log1p(data.y)
    nonzero = (data.train_x != 0).sum(axis=1)
    return {
        "data_hash": data.data_hash,
        "columns": len(data.columns),
        "train": describe_rows(data.train_x),
        "test": describe_rows(data.test_x),
        "train_duplicate_columns": int(x.shape[1] - len(column_first)),
        "target": {
            "quantiles": quantiles(data.y),
            "unique": len(np.unique(data.y)),
            "log1p_std": round(float(log_y.std()), 4),
            "corr_log1p_with_log1p_nonzero_count": round(
                float(np.corrcoef(log_y, np.log1p(nonzero))[0, 1]), 4
            ),
        },
        "structure": {
            "series": int(s.order.shape[0]),
            "width": int(s.order.shape[1]),
            "links": len(s.links),
            "links_between_train_and_test": int((in_train[:, 0] != in_train[:, 1]).sum()),
            **{name: describe_chains(s, part) for name, part in parts.items()},
        },
        "null_control": {"series": int(null.order.shape[0]), "links": len(null.links)},
        # 全学習行の target で決めた参考値。CV では外側の学習行だけで決め直す
        "target_location": None if location is None else vars(location),
        "recovered_target": {
            "train_rows": int(known[:n].sum()),
            "train_rate": round(float(known[:n].mean()), 4),
            "train_exact_rate": float((np.abs(value[:n][known[:n]] - y_known) <= 0.01).mean()),
            "test_rows": int(known[n:].sum()),
            "test_rate": round(float(known[n:].mean()), 4),
            "test_rate_within_2_decimals_rows": round(float(known[n:][cent[n:]].mean()), 4),
            "train_log1p_target_mean": {
                "recovered": round(float(log_y[known[:n]].mean()), 4),
                "not_recovered": round(float(log_y[~known[:n]].mean()), 4),
            },
        },
    }


if __name__ == "__main__":
    run_report(compute)
