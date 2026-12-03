"""保存 OOF と確定済み export から言語別診断を作る。"""

import argparse
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from experiment import COMP, OUTPUT, load_dataset, score
from prepare import fingerprint
from sklearn.metrics import roc_auc_score

from kumite.crossfit import folds_to_splits
from kumite.experiments import ExperimentRecord
from kumite.provenance import checked_bytes
from kumite.quality_gates import dense_oof, verify_cv_run, verify_export
from kumite.ranking import auc_pair_counts
from kumite.runs import RunStore


def by_language(frame: pd.DataFrame, y: np.ndarray, pred: np.ndarray) -> dict[str, object]:
    result: dict[str, object] = {}
    within_pairs, within_sum = 0, 0.0
    for language, rows in frame.groupby("lang").indices.items():
        labels, values = y[rows], pred[rows]
        positives = int(labels.sum())
        comparisons = positives * (len(labels) - positives)
        auc = score(labels, values) if comparisons else None
        if auc is not None:
            within_pairs += comparisons
            within_sum += auc * comparisons
        result[str(language)] = {"n": len(rows), "positives": positives, "auc": auc}
    pairs: dict[str, dict[str, float | None]] = {}
    for left, rows in frame.groupby("lang").indices.items():
        pos = pred[rows][y[rows] == 1]
        pairs[str(left)] = {}
        for right, cols in frame.groupby("lang").indices.items():
            neg = pred[cols][y[cols] == 0]
            wins, count = auc_pair_counts(pos, neg)
            pairs[str(left)][str(right)] = wins / count if count else None
    pooled = score(y, pred)
    all_pairs = int(y.sum()) * (len(y) - int(y.sum()))
    return {
        "pooled_auc": pooled,
        "positive_by_negative_language_auc": pairs,
        "by_language": result,
        "within_language_pair_auc": within_sum / within_pairs if within_pairs else None,
        "cross_language_pair_auc": (pooled * all_pairs - within_sum) / (all_pairs - within_pairs)
        if all_pairs > within_pairs
        else None,
    }


def bootstrap(
    y: np.ndarray, base: np.ndarray, other: np.ndarray, groups: np.ndarray
) -> dict[str, object]:
    _, inverse = np.unique(groups, return_inverse=True)
    count = int(inverse.max()) + 1
    rng = np.random.default_rng(42)
    differences = []
    for _ in range(2000):
        weights = np.bincount(rng.integers(count, size=count), minlength=count)[inverse]
        if len(np.unique(y[weights > 0])) == 2:
            a = roc_auc_score(y, base, sample_weight=weights)
            b = roc_auc_score(y, other, sample_weight=weights)
            differences.append(float(b - a))
    if not differences:
        raise ValueError("No eligible bootstrap replicates")
    return {
        "seed": 42,
        "effective": len(differences),
        "ci95": np.percentile(differences, [2.5, 97.5]).tolist(),
    }


def development(base: str, candidate: str, *, historical: bool = False) -> dict[str, object]:
    data = load_dataset(COMP, historical=historical)
    dev = data.tables["dev"]
    labels = dev["toxic"].to_numpy(dtype=int)
    splits = folds_to_splits(dev["fold"].to_numpy(dtype=int))
    store = RunStore(COMP)
    captured: dict[str, np.ndarray] = {}
    evidence: dict[str, str] = {}

    def capture(values: np.ndarray, record: ExperimentRecord) -> None:
        captured[record.run_id] = values
        evidence[record.run_id] = record.artifacts["cv_evidence.json"]

    assess = dense_oof(
        labels,
        splits,
        score,
        expected_shape=labels.shape,
        data_hash=data.manifest_hash,
        capture_oof=capture,
    )
    for run in (base, candidate):
        verify_cv_run(store, run, assess)
    return {
        "baseline": by_language(dev, labels, captured[base]),
        "candidate": by_language(dev, labels, captured[candidate]),
        "paired_group_bootstrap": bootstrap(
            labels, captured[base], captured[candidate], dev["group"].to_numpy()
        ),
        "cv_evidence": evidence,
    }


OFFICIAL_TEST = "100e8d00e208141b34ab923c7bc1fd31d264fe21592495c3d98c89fa24fe9cd0"
OFFICIAL_LABELS = "73f1e954dc85f05a39ade7fed6dedbb7e148453e0c6d8f0b3346bb2d685cf7cf"


def external(run: str, labels_path: Path) -> dict[str, object]:
    store = RunStore(OUTPUT / "exports")
    record = verify_export(store, run)
    path = store.artifact_path(run, "submission.csv")
    pred = pd.read_csv(
        BytesIO(checked_bytes(path, record.artifacts["submission.csv"])), dtype={"id": str}
    )
    test = pd.read_csv(
        BytesIO(checked_bytes(COMP / "data/test.csv", OFFICIAL_TEST)),
        dtype={"id": str},
        usecols=["id", "lang"],
    )
    if (
        list(pred.columns) != ["id", "toxic"]
        or not pred["id"].is_unique
        or not test["id"].is_unique
        or set(pred["id"]) != set(test["id"])
    ):
        raise ValueError("Export IDs differ from official test IDs")
    test = test.set_index("id").loc[pred["id"]].reset_index()
    label_bytes = checked_bytes(labels_path, OFFICIAL_LABELS)
    labels = pd.read_csv(BytesIO(label_bytes), dtype={"id": str})
    if not labels["id"].is_unique or set(labels["id"]) != set(test["id"]):
        raise ValueError("Official test label IDs do not cover the test set")
    raw = labels.set_index("id").loc[test["id"], "toxic"].to_numpy()
    if not np.isin(raw, (0, 1)).all():
        raise ValueError("Unexpected official test labels")
    return {
        "run_id": run,
        "method": "local official public test labels, ROC AUC",
        "rows": len(test),
        "export_evidence_sha256": record.artifacts["export_evidence.json"],
        "submission_sha256": record.artifacts["submission.csv"],
        "test_sha256": OFFICIAL_TEST,
        "label_source_sha256": OFFICIAL_LABELS,
        "label_csv_sha256": fingerprint(label_bytes),
        **by_language(test, raw.astype(int), pred["toxic"].to_numpy(dtype=float)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    dev = subparsers.add_parser("dev")
    dev.add_argument("baseline")
    dev.add_argument("candidate")
    dev.add_argument("--historical", action="store_true")
    test = subparsers.add_parser("test")
    test.add_argument("export")
    test.add_argument("labels", type=Path)
    args = parser.parse_args()
    result = (
        development(args.baseline, args.candidate, historical=args.historical)
        if args.action == "dev"
        else external(args.export, args.labels)
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
