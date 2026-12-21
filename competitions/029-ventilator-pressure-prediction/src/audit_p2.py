"""P2 の検査を原本データで実行し、README に載せる要約を出す。

uv run python competitions/029-ventilator-pressure-prediction/src/audit_p2.py
"""

from __future__ import annotations

import json

import numpy as np
from data import load_dataset
from pipeline import (
    check_feature_breath_locality,
    check_feature_label_independent,
    check_train_state_validation_independent,
)
from split import build_splits, verify_breath_group_split


def main() -> None:
    data = load_dataset()
    b, p = data.train, data.pressure
    splits = build_splits(b)
    state = check_train_state_validation_independent(b, p, splits)
    out: dict[str, object] = {
        "data_hash": data.data_hash,
        "split": verify_breath_group_split(b, splits),
        "feature_label_independence": check_feature_label_independent(b, p, splits, test=data.test),
        "feature_breath_locality": check_feature_breath_locality(b),
        "train_state_validation_independence": {
            "checked_folds": state["checked_folds"],
            "grids": [s["grid"] for s in state["states"]],  # type: ignore[index]
        },
        "test_breath_locality": check_feature_breath_locality(data.test),
        "valid_pressure_on_train_grid": all(
            bool(np.isin(np.unique(p[va]), np.unique(p[tr])).all()) for tr, va in splits
        ),
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
