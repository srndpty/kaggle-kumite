"""固定分割で各候補の順位差・誤りを集計する。"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from experiment import COMP, contract, score
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
    roc_curve,
)

from kumite.experiments import ExperimentRecord
from kumite.provenance import array_sha256
from kumite.quality_gates import dense_oof, verify_cv_run
from kumite.runs import RunStore


def auc_interval(
    target: np.ndarray, base: np.ndarray, other: np.ndarray, groups: np.ndarray
) -> dict[str, object]:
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
    return {
        "interval": np.percentile(differences, [2.5, 97.5]).tolist(),
        "seed": 42,
        "valid_replicates": len(differences),
        "requested_replicates": 2000,
    }


def group_errors(
    labels: np.ndarray, probabilities: np.ndarray, keys: pd.Series
) -> list[dict[str, object]]:
    predicted_positive = probabilities >= 0.5
    frame = pd.DataFrame(
        {
            "group": keys.to_numpy(),
            "images": 1,
            "positives": labels,
            "probability": probabilities,
            "false_negatives": (labels == 1) & ~predicted_positive,
            "false_positives": (labels == 0) & predicted_positive,
        }
    )
    summary: list[dict[str, object]] = []
    for name, rows in frame.groupby("group", dropna=False):
        y = rows["positives"].to_numpy()
        score_values = rows["probability"].to_numpy()
        summary.append(
            {
                "group": str(name),
                "images": len(rows),
                "positives": int(y.sum()),
                "false_negatives": int(rows["false_negatives"].sum()),
                "false_positives": int(rows["false_positives"].sum()),
                "auc": float(roc_auc_score(y, score_values)) if len(np.unique(y)) == 2 else None,
            }
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument("--split", type=Path, default=COMP / "outputs" / "patient-duplicate-v1.csv")
    parser.add_argument("--historical", action="store_true", help="公開済み v1 記録を監査する")
    args = parser.parse_args()
    train, _, labels, splits, data_hash, assignments, _ = contract(
        args.split, historical=args.historical
    )
    rows = np.sort(np.concatenate([valid for _, valid in splits]))
    captured: dict[str, np.ndarray] = {}
    provenance: dict[str, dict[str, str]] = {}

    def capture(oof: np.ndarray, record: ExperimentRecord) -> None:
        captured[record.run_id] = oof
        provenance[record.run_id] = {
            name: record.artifacts[name] for name in ("oof.npy", "cv_evidence.json")
        }

    assess = dense_oof(
        labels, splits, score, expected_shape=labels.shape, data_hash=data_hash, capture_oof=capture
    )
    store = RunStore(COMP)

    def read(run: str) -> np.ndarray:
        verify_cv_run(store, run, assess)
        return captured.pop(run)[rows]

    base, other = read(args.baseline), read(args.candidate)
    targets = labels[rows]
    used = train.iloc[rows]
    groups = assignments["group_id"].to_numpy()[rows]
    count = train.groupby("patient_id")["image_name"].transform("size").iloc[rows]
    fpr, tpr, _ = roc_curve(targets, other)
    high_sensitivity = {str(aim): float(1 - fpr[tpr >= aim].min()) for aim in (0.90, 0.95)}
    correction = {}
    if store.record(args.candidate).model == "E03":
        corrected = other / (5 - 4 * other)
        correction = {
            "raw_brier": float(brier_score_loss(targets, other)),
            "baseline_brier": float(brier_score_loss(targets, base)),
            "corrected_brier": float(brier_score_loss(targets, corrected)),
            "corrected_log_loss": float(log_loss(targets, corrected)),
        }
    print(
        json.dumps(
            {
                "baseline": args.baseline,
                "candidate": args.candidate,
                "auc_delta": score(targets, other) - score(targets, base),
                "paired_bootstrap": auc_interval(targets, base, other, groups),
                "provenance": {
                    "runs": provenance,
                    "data_hash": data_hash,
                    "labels_sha256": array_sha256(labels),
                    "split_hash": store.record(args.candidate).split_hash,
                },
                "specificity_at_sensitivity": high_sensitivity,
                "partial_auc_tpr_above_80": float(
                    (roc_auc_score(1 - targets, -other, max_fpr=0.2) - 0.5) * (2 * 0.2 - 0.2**2)
                    + 0.5 * 0.2**2
                ),
                "positive_odds_correction": correction,
                "average_precision": float(average_precision_score(targets, other)),
                "log_loss": float(log_loss(targets, other, labels=[0, 1])),
                "error_threshold": 0.5,
                "by_site": group_errors(
                    targets,
                    other,
                    used["anatom_site_general_challenge"].fillna("missing"),
                ),
                "by_patient_image_count": group_errors(
                    targets, other, pd.cut(count, [0, 5, 20, np.inf]).astype(str)
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
