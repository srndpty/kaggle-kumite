"""原寸 OOF を照合し、船面積・空画像・複数船で比較する。"""

import argparse

import numpy as np
from masks import f2, instances, intersection, ious, matches
from prepare import COMP, SEED, current
from run import assessor, read_predictions

from kumite.quality_gates import verify_cv_run
from kumite.runs import RunStore


def analyze(baseline: str, candidate: str) -> None:
    _, identity, rows = current()
    assess = assessor(rows, identity)
    store = RunStore(COMP)
    keys = [row["id"] for row in rows]
    truth = [instances(row["truth"]) for row in rows]
    groups: dict[str, list[float]] = {}
    scores = []
    for tag in (baseline, candidate):
        verify_cv_run(store, tag, assess)
        result = read_predictions(store.artifact_path(tag, "oof.csv"), keys)
        f2s, empty, multiple = [], [], []
        small_hits = small_count = merged = 0
        for y, encodings in zip(truth, result, strict=True):
            preds = instances(encodings)
            overlap = ious(y, preds)
            value = f2(overlap)
            f2s.append(value)
            if not y:
                empty.append(bool(preds))
            if len(y) > 1:
                multiple.append(value)
                merged += int(any(sum(intersection(t, p) > 0 for t in y) >= 2 for p in preds))
            small = {i for i, target in enumerate(y) if target.area < 100}
            small_count += len(small)
            small_hits += len(small.intersection(matches(overlap, 0.5)[0]))
        scores.append(np.asarray(f2s))
        print(
            tag,
            "empty false positive",
            sum(empty),
            len(empty),
            "small recall",
            small_hits,
            small_count,
            "multi F2",
            float(np.mean(multiple)),
            len(multiple),
            "merged images",
            merged,
        )
    for row, diff in zip(rows, scores[1] - scores[0], strict=True):
        group = groups.setdefault(row["group"], [0.0, 0.0])
        group[0] += float(diff)
        group[1] += 1
    blocks = np.asarray([groups[group] for group in sorted(groups)])
    rng = np.random.default_rng(SEED)
    deltas = []
    for _ in range(2000):
        total, count = blocks[rng.integers(len(blocks), size=len(blocks))].sum(axis=0)
        deltas.append(total / count)
    print(
        candidate,
        "-",
        baseline,
        float((scores[1] - scores[0]).mean()),
        "CI",
        np.quantile(deltas, (0.025, 0.975)).tolist(),
        "groups",
        len(blocks),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    args = parser.parse_args()
    analyze(args.baseline, args.candidate)
