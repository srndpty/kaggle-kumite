"""封印済み #009 証跡の復元と開発診断。既存 run には書き込まない。"""

import argparse
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import polars as pl
from experiment import (
    COLUMNS,
    COMP,
    OUTPUT,
    P4,
    P6,
    Prepared,
    audit,
    cv_data,
    fit,
    holdout_receipt,
    plan_for,
    predict,
    score,
    validate_features,
)
from sklearn.metrics import roc_auc_score

from kumite.paths import REPO_ROOT
from kumite.provenance import checked_bytes, file_sha256
from kumite.quality_gates import dense_oof, verify_export, verify_selection
from kumite.runs import RunStore


def originals() -> dict[str, bytes]:
    store = RunStore(OUTPUT / "exports")
    record = verify_export(store, "F00")
    name = "export_evidence.json"
    evidence = json.loads(checked_bytes(store.artifact_path("F00", name), record.artifacts[name]))
    source = json.loads(evidence["source"])["files"]
    return {
        name: checked_bytes(
            OUTPUT / "sealed-source" / name,
            source[f"{COMP.relative_to(REPO_ROOT).as_posix()}/src/{name}"],
        )
        for name in ("prepare.py", "experiment.py")
    }


def historical(cache: Path) -> Prepared:
    originals()
    path = OUTPUT / "prepared"
    manifest = json.loads((path / "manifest.json").read_bytes())
    if file_sha256(OUTPUT / "sealed-source/prepare.py") != manifest["generator"]:
        raise ValueError("Historical generator differs")
    files = manifest["files"]
    shards = sorted(name for name in files if name.startswith("features-"))
    if not shards:
        raise ValueError("No sealed feature shards")
    features = pl.concat(
        [pl.read_parquet(BytesIO(checked_bytes(cache / n, files[n]))) for n in shards]
    )
    validate_features(features)
    return Prepared(path, file_sha256(path / "manifest.json"), files, features)


def quantiles(values: np.ndarray) -> list[float]:
    return np.quantile(values, [0, 0.1, 0.5, 0.9, 0.99, 1]).tolist()


def diagnose(cache: Path, destination: Path) -> None:
    data = historical(cache)
    cv = cv_data(data)
    assessor = dense_oof(cv.y, cv.splits, score, expected_shape=cv.y.shape, data_hash=data.digest)
    store = RunStore(COMP)
    p4, _, _ = plan_for(P4)
    p6, columns, _ = plan_for(P6)
    verify_selection(store, p4, OUTPUT / "selection.json", assessor)
    selected = verify_selection(store, p6, OUTPUT / "selection-p6.json", assessor)
    holdout = data.join(data.read("valid-2.parquet"))
    export = RunStore(OUTPUT / "exports")
    record = verify_export(export, "F00")
    saved = np.load(
        BytesIO(
            checked_bytes(
                export.artifact_path("F00", "holdout.npy"), record.artifacts["holdout.npy"]
            )
        ),
        allow_pickle=False,
    )
    selection_digest = file_sha256(OUTPUT / "selection-p6.json")
    if record.artifacts["selection.json"] != selection_digest:
        raise ValueError("Historical export selection differs from the verified receipt")
    holdout_audit = holdout_receipt(holdout, saved, selection_digest)
    if json.loads(export.artifact_path("F00", "holdout.json").read_bytes()) != audit(
        holdout, saved
    ):
        raise ValueError("Historical holdout audit differs")

    predictions = {
        run: np.load(store.artifact_path(run, "oof.npy"), allow_pickle=False, mmap_mode="r")
        for run in ("E00", "E01", "E03", "S01")
    }
    summary = []
    _, recipes, _ = plan_for(P4)
    for k, ((_, idx), train, valid) in enumerate(zip(cv.splits, cv.train, cv.valid, strict=True)):
        y = valid["official"].to_numpy()
        x = valid["ip_count"].to_numpy()
        train_counts = train["ip_count"].to_numpy()
        lo, hi = np.quantile(train_counts, [0.5, 0.9])
        maximum = int(train_counts.max())
        feature_summary = {}
        for col in COLUMNS[-4:]:
            tr = train[col].drop_nulls().to_numpy()
            values = valid[col].to_numpy()
            known = np.isfinite(values)
            feature_summary[col] = {
                "missing_valid": int((~known).sum()),
                "train": quantiles(tr),
                "valid": quantiles(values[known]),
                "positive": quantiles(values[known & (y == 1)]),
                "negative": quantiles(values[known & (y == 0)]),
                "above_train_max": float(np.mean(values[known] > tr.max())),
                "auc": float(roc_auc_score(y[known], values[known])),
            }
        runs = {}
        masks = [
            x <= lo,
            (x > lo) & (x <= hi),
            (x > hi) & (x <= maximum),
            x > maximum,
        ]
        for run, pred in predictions.items():
            values = pred[idx]
            levels, counts = np.unique(values, return_counts=True)
            runs[run] = {
                "quantiles": quantiles(values),
                "tied_row_share": float(counts[counts > 1].sum() / len(values)),
                "modal_share": float(counts.max() / len(values)),
                "distinct": len(levels),
                "count_band_auc": [
                    score(y[mask], values[mask]) if np.unique(y[mask]).size == 2 else None
                    for mask in masks
                ],
                "score_band_positives": [
                    [int(mask.sum()), int(y[mask].sum())]
                    for mask in [values <= np.median(values), values > np.median(values)]
                ],
            }
        model = fit(train, recipes["E01"])
        values = predict(model, valid, recipes["E01"])
        np.testing.assert_allclose(values, predictions["E01"][idx], rtol=0, atol=1e-12)
        importance = {
            kind: dict(
                zip(
                    model.feature_name(),
                    model.feature_importance(importance_type=kind).tolist(),
                    strict=True,
                )
            )
            for kind in ("split", "gain")
        }
        summary.append(
            {
                "fold": k,
                "features": feature_summary,
                "predictions": runs,
                "ip_band_cutoffs": [float(lo), float(hi), maximum],
                "ip_band_counts": [[int(m.sum()), int(y[m].sum())] for m in masks],
                "E01_importance": importance,
            }
        )
        print(f"Fold {k} verified", flush=True)
    payload = {
        "winner": selected.winner,
        "columns": columns[selected.winner],
        "feature_rows": data.features.height,
        "folds": summary,
        "historical_holdout": holdout_audit,
    }
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    restore = commands.add_parser("restore")
    restore.add_argument("destination", type=Path)
    audit_cli = commands.add_parser("diagnose")
    audit_cli.add_argument("cache", type=Path)
    audit_cli.add_argument("destination", type=Path)
    args = cli.parse_args()
    if args.action == "restore":
        payloads = originals()
        args.destination.mkdir()
        for filename, contents in payloads.items():
            (args.destination / filename).write_bytes(contents)
    else:
        diagnose(args.cache, args.destination)
