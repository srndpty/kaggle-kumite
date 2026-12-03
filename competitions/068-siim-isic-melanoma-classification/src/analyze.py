"""固定分割で各候補の順位差・誤りを集計する。"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from experiment import COMP, contract, score
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from kumite.quality_gates import dense_oof
from kumite.runs import RunStore


def auc_interval(
    target: np.ndarray, base: np.ndarray, other: np.ndarray, groups: np.ndarray
) -> list[float]:
    _, group_index = np.unique(groups, return_inverse=True)
    count = int(group_index.max()) + 1
    random = np.random.default_rng(42)
    differences: list[float] = []
    for _ in range(2000):
        weights = np.bincount(random.integers(count, size=count), minlength=count)[group_index]
        if len(np.unique(target[weights > 0])) == 2:
            first = roc_auc_score(target, base, sample_weight=weights)
            second = roc_auc_score(target, other, sample_weight=weights)
            differences.append(float(second - first))
    if not differences:
        raise ValueError("No bootstrap sample contained both classes")
    return np.percentile(differences, [2.5, 97.5]).tolist()


def group_errors(
    labels: np.ndarray, predicted_positive: np.ndarray, keys: pd.Series
) -> list[dict[str, object]]:
    frame = pd.DataFrame(
        {
            "group": keys.to_numpy(),
            "images": 1,
            "positives": labels,
            "false_negatives": (labels == 1) & ~predicted_positive,
            "false_positives": (labels == 0) & predicted_positive,
        }
    )
    records = frame.groupby("group", dropna=False).sum().reset_index().to_dict(orient="records")
    return [{str(key): value for key, value in record.items()} for record in records]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument("--split", type=Path, default=COMP / "outputs" / "patient-duplicate-v1.csv")
    args = parser.parse_args()
    train, _, labels, splits, data_hash = contract(args.split)
    rows = np.sort(np.concatenate([valid for _, valid in splits]))
    assess = dense_oof(labels, splits, score, expected_shape=labels.shape, data_hash=data_hash)
    store = RunStore(COMP)

    def read(run: str) -> np.ndarray:
        assess(lambda name: store.artifact_path(run, name), store.record(run))
        return store.load_array(run, "oof.npy")[rows]

    base, other = read(args.baseline), read(args.candidate)
    targets = labels[rows]
    used = train.iloc[rows]
    groups = pd.read_csv(args.split)["group_id"].to_numpy()[rows]
    # 閾値0.5での診断は、候補選定とは独立に報告する。
    predicted_positive = other >= 0.5
    count = used.groupby("patient_id")["image_name"].transform("size")
    print(
        json.dumps(
            {
                "baseline": args.baseline,
                "candidate": args.candidate,
                "auc_delta": score(targets, other) - score(targets, base),
                "paired_auc_delta_95_percent": auc_interval(targets, base, other, groups),
                "average_precision": float(average_precision_score(targets, other)),
                "log_loss": float(log_loss(targets, other, labels=[0, 1])),
                "error_threshold": 0.5,
                "by_site": group_errors(
                    targets,
                    predicted_positive,
                    used["anatom_site_general_challenge"].fillna("missing"),
                ),
                "by_patient_image_count": group_errors(
                    targets, predicted_positive, pd.cut(count, [0, 1, 5, 20, np.inf]).astype(str)
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
