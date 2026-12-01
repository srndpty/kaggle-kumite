"""保存 OOF の部分集団指標と撮影シーン単位のペア bootstrap。"""

import argparse
import json
from pathlib import Path

import numpy as np
from contrail_data import checked_bytes
from train import MANIFEST, OOF, ROOT, assessor, global_dice, load_manifest, saved_counts

from kumite.quality_gates import verify_cv_run
from kumite.runs import RunStore


def grouped_delta(before: np.ndarray, after: np.ndarray, groups: list[str]) -> list[float]:
    _, indices = np.unique(groups, return_inverse=True)
    n_groups = int(indices.max()) + 1
    totals = np.zeros((2, n_groups, 3), dtype=np.int64)
    for index, values in enumerate((before, after)):
        np.add.at(totals[index], indices, values)
    rng = np.random.default_rng(82)
    samples = rng.integers(n_groups, size=(2000, n_groups))
    tp, fp, fn = totals[:, samples].sum(axis=2).transpose(2, 0, 1)
    denominator = 2 * tp + fp + fn
    scores = np.divide(
        2 * tp, denominator, out=np.zeros_like(tp, dtype=float), where=denominator > 0
    )
    return np.quantile(scores[1] - scores[0], (0.025, 0.975)).tolist()


def diagnostics(counts: np.ndarray) -> dict[str, float | int | None]:
    tp, fp, fn = counts.T
    area = tp + fn
    empty = area == 0
    result: dict[str, float | int | None] = {
        "global_dice": global_dice(counts),
        "empty_tiles": int(empty.sum()),
        "empty_false_positive_rate": float(np.mean(fp[empty] > 0)) if empty.any() else None,
        "pixel_recall": float(tp.sum() / area.sum()) if area.any() else None,
    }
    for title, subset in (("1-99", (area > 0) & (area < 100)), ("100+", area >= 100)):
        result[f"dice_{title}"] = global_dice(counts[subset]) if subset.any() else None
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    args = parser.parse_args()
    manifest, digest = load_manifest(args.manifest)
    validation = manifest["validation"]
    groups = [manifest["validation_groups"][key] for key in sorted(validation)]
    store = RunStore(ROOT)
    counts = []
    for run_id in (args.baseline, args.candidate):
        record = verify_cv_run(store, run_id, assessor(manifest, digest))
        payload = checked_bytes(store.artifact_path(run_id, OOF), record.artifacts[OOF])
        counts.append(saved_counts(payload, validation))
    result = {
        "baseline": {"run_id": args.baseline, **diagnostics(counts[0])},
        "candidate": {"run_id": args.candidate, **diagnostics(counts[1])},
        "groups": len(set(groups)),
        "paired_delta_95_ci": grouped_delta(counts[0], counts[1], groups),
    }
    rendered = json.dumps(result, indent=2, allow_nan=False)
    print(rendered)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(rendered + "\n")


if __name__ == "__main__":
    main()
