"""P2 の分割とリーク経路の検査。`python audit_p2.py --write <ID>` / `--audit <ID>`。"""

from __future__ import annotations

from typing import Any

import numpy as np
from data import load_dataset
from invariants import (
    build_structure,
    check_states_label_independent,
    check_structure_label_free,
    fit_boundaries,
    thresholds,
)
from report_io import run_report
from split import N_FOLDS, SPLIT_VERSION, build_folds, build_inner, check_inner, check_outer
from structure import on_cent_rows
from target_link import check_locations_agree

from kumite.crossfit import folds_to_splits, split_roles
from kumite.provenance import array_sha256


def compute() -> dict[str, Any]:
    data = load_dataset()
    x, n = data.all_features(), data.n_train
    structure = build_structure(data)
    chain = structure.chain[:n]
    splits = folds_to_splits(build_folds(data.y, chain))
    inners = [build_inner(data.y[train], chain, train) for train, _ in splits]
    states = check_states_label_independent(
        x, structure, data.y, fit_boundaries(splits, inners)
    ).states
    outer_states = [states[f"fold{k}/outer_train"] for k in range(len(splits))]

    log_y = np.log1p(data.y)
    known_oof = np.zeros(n, dtype=bool)
    fold_rows: list[dict[str, Any]] = []
    for outer, inner, state in zip(splits, inners, outer_states, strict=True):
        valid_idx = outer[1]
        value = state.recovered[valid_idx]
        known = ~np.isnan(value)
        known_oof[valid_idx] = known
        fold_rows.append(
            {
                "valid_rows": len(valid_idx),
                "log1p_target_mean": round(float(log_y[valid_idx].mean()), 4),
                "log1p_target_std": round(float(log_y[valid_idx].std()), 4),
                "recovered_rate": round(float(known.mean()), 4),
                "recovered_exact_rate": float(
                    (np.abs(value[known] - data.y[valid_idx][known]) <= 0.01).mean()
                ),
                "inner": check_inner(inner, outer, chain),
            }
        )

    # 位置が一致すれば、復元値は特徴量だけで決まるので、どの fold で読んでも同じになる
    agreement = check_locations_agree({k: s.location for k, s in enumerate(outer_states)}, N_FOLDS)
    test_value = outer_states[0].recovered[n:]
    if any(not np.array_equal(test_value, s.recovered[n:], equal_nan=True) for s in outer_states):
        raise ValueError("fold によって test の復元値が違います")
    test_known = ~np.isnan(test_value)
    n_unrecovered = int((~known_oof).sum())
    return {
        "data_hash": data.data_hash,
        "thresholds": thresholds(),
        "split_version": SPLIT_VERSION,
        "split_hash": array_sha256(split_roles(n, splits)),
        "split_chain_group_disjoint": check_outer(splits, chain),
        "structure_label_free": check_structure_label_free(data, structure),
        "states": {name: state.snapshot() for name, state in states.items()},
        "fold_location_agreement": agreement,
        "test_recovery": {
            "rows": int(test_known.sum()),
            "rate": float(test_known.mean()),
            "rate_within_2_decimals_rows": float(test_known[on_cent_rows(data.test_x)].mean()),
            "mask_sha256": array_sha256(test_known),
            "values_sha256": array_sha256(test_value),
        },
        # 選定に使う行の集合。復元の可否は、その行を検証する fold の状態で決める
        "selection_rows": {
            "n_unrecovered": n_unrecovered,
            "unrecovered_rate": n_unrecovered / n,
            "chains": len(np.unique(chain[~known_oof])),
            "mask_sha256": array_sha256(known_oof),
        },
        "folds": fold_rows,
    }


if __name__ == "__main__":
    run_report(compute)
