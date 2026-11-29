"""保存 OOF を検証し、ペアの区分別結果と成分単位 bootstrap を集計する。"""

import argparse
import json
from dataclasses import asdict

import pandas as pd
from model import SEED, SIDES
from split import assign_folds, pair_keys
from train import COMP, agreement, check_input, evaluate, load_inputs

from kumite.bootstrap import group_bootstrap_diff
from kumite.quality_gates import dense_oof, verify_cv_run
from kumite.runs import RunStore


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()
    pairs, digest = load_inputs()
    keys = pair_keys(pairs)
    _, groups = assign_folds(keys)
    labels, splits, _ = evaluate(pairs, digest)
    store = RunStore(COMP)
    assess = dense_oof(labels, splits, agreement, expected_shape=labels.shape, data_hash=digest)
    predictions = {}
    for run in args.runs:
        verify_cv_run(store, run, assess)
        predictions[run] = store.load_array(run, "oof.npy") > 0

    less, more = keys.to_numpy().T
    unordered = pd.DataFrame(
        [(*sorted((a, b)), a < b) for a, b in zip(less, more, strict=True)],
        columns=["first", "second", "direction"],
    )
    grouped = unordered.groupby(["first", "second"])["direction"]
    conflict = grouped.transform("nunique").to_numpy() > 1
    repeat = grouped.transform("size").to_numpy() > 1
    length = pairs[list(SIDES)].map(len).max(axis=1).to_numpy()
    base = predictions[args.runs[0]]
    results = {}
    for run, pred in predictions.items():
        slices = {}
        for name, mask in {
            "single": ~repeat,
            "repeated_agree": repeat & ~conflict & (less != more),
            "conflict": conflict,
            "same_comment": less == more,
            "max_chars_under_100": length < 100,
            "max_chars_100_to_299": (length >= 100) & (length < 300),
            "max_chars_300_plus": length >= 300,
        }.items():
            slices[name] = {
                "rows": int(mask.sum()),
                "agreement": float(pred[mask].mean()) if mask.any() else None,
            }
        interval = (
            asdict(
                group_bootstrap_diff(
                    base, pred, groups, transform=lambda x: x, n_bootstrap=1000, seed=SEED
                )
            )
            if run != args.runs[0]
            else None
        )
        results[run] = {"slices": slices, "bootstrap": interval}
    check_input(digest)
    print(json.dumps(results, allow_nan=False))


if __name__ == "__main__":
    main()
