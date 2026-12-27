"""全量を監査する。既存の記録は上書きせず照合する。"""

import json

import numpy as np
import pandas as pd
from design import (
    AUDIT,
    DATA,
    FIELDS,
    INPUTS,
    N_FOLDS,
    SAMPLES,
    check_sample,
    identity,
    make_folds,
    read_rows,
    split_hash,
    title_groups,
)

from kumite.provenance import array_sha256, file_sha256


def profile(rows: pd.DataFrame) -> dict[str, object]:
    return {
        "rows": len(rows),
        "empty": {k: int(rows[k].eq("").sum()) for k in FIELDS},
        "unique": {k: int(rows[k].nunique()) for k in FIELDS},
        "description_placeholder": int(rows["item_description"].eq("No description yet").sum()),
        "shipping": rows["shipping"].value_counts().to_dict(),
        "condition": rows["item_condition_id"].value_counts().to_dict(),
    }


def audit_inputs() -> dict[str, object]:
    train = read_rows("train.tsv")
    groups = title_groups(train)
    folds = make_folds(groups)
    counts = np.bincount(groups)
    price = train["price"]
    audit: dict[str, object] = {
        "train": profile(train),
        "train_identity": identity(train),
        "price_quantiles": price.quantile([0, 0.01, 0.25, 0.5, 0.75, 0.95, 0.99, 1]).to_dict(),
        "zero_price": int(price.eq(0).sum()),
        "duplicate_features_excess": int(train.duplicated(subset=FIELDS).sum()),
        "groups": len(counts),
        "largest_group": int(counts.max()),
        "repeated_title_rows": int(counts[counts > 1].sum()),
        "groups_sha256": array_sha256(groups),
        "split_sha256": split_hash(groups, folds),
        "folds": [
            {
                "valid": int((folds == k).sum()),
                "groups": len(np.unique(groups[folds == k])),
                "zero": int(price[folds == k].eq(0).sum()),
                "median": float(price[folds == k].median()),
            }
            for k in range(N_FOLDS)
        ],
    }
    del train
    for test, sample in SAMPLES.items():
        rows = read_rows(test)
        check_sample(rows["test_id"].to_numpy(), pd.read_csv(DATA / sample))
        audit[test] = {**profile(rows), "identity": identity(rows)}
        del rows
    audit["files"] = {name: file_sha256(DATA / name) for name in INPUTS}
    return audit


if __name__ == "__main__":
    text = json.dumps(audit_inputs(), ensure_ascii=False, indent=2) + "\n"
    if AUDIT.exists():
        if json.loads(AUDIT.read_text(encoding="utf-8")) != json.loads(text):
            raise ValueError("監査結果が既存の記録と不一致")
    else:
        AUDIT.write_text(text, encoding="utf-8", newline="\n")
    print(AUDIT.name, file_sha256(AUDIT))
