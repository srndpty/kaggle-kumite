"""原寸 OOF を照合し、船面積・空画像・複数船で比較する。"""

import argparse

import numpy as np
from masks import NATIVE, decode, f2, instances, intersection, ious, matches
from PIL import Image
from prepare import COMP, SEED, SIZE, current
from run import assessor, read_predictions

from kumite.quality_gates import verify_cv_run
from kumite.runs import RunStore


def analyze(baseline: str, candidate: str, *, historical: bool = False) -> None:
    _, identity, rows = current(historical=historical)
    assess = assessor(rows, identity)
    store = RunStore(COMP)
    keys = [row["id"] for row in rows]
    truth = [instances(row["truth"]) for row in rows]
    groups: dict[str, list[float]] = {}
    scores = []
    counts = []
    bands = ((0, 100), (100, 1000), (1000, NATIVE[0] * NATIVE[1] + 1))
    if candidate.startswith("E04"):
        for lo, hi in bands:
            masks = [
                rle
                for row, targets in zip(rows, truth, strict=True)
                for rle, target in zip(row["truth"], targets, strict=True)
                if lo <= target.area < hi
            ]
            vanished = sum(
                not np.asarray(
                    Image.fromarray(decode(rle)).resize((SIZE, SIZE), Image.Resampling.NEAREST)
                ).any()
                for rle in masks
            )
            print("resize", lo, hi, vanished, len(masks))
    for tag in (baseline, candidate):
        verify_cv_run(store, tag, assess)
        result = read_predictions(store.artifact_path(tag, "oof.csv"), keys)
        f2s, empty, multiple = [], [], []
        small_hits = small_count = merged = split = positive_empty = 0
        positive = []
        area_results: list[list[tuple[int, int, float]]] = [[] for _ in bands]
        for y, encodings in zip(truth, result, strict=True):
            preds = instances(encodings)
            overlap = ious(y, preds)
            value = f2(overlap)
            f2s.append(value)
            if not y:
                empty.append(bool(preds))
            else:
                positive.append(value)
                positive_empty += int(not preds)
                split += int(any(sum(intersection(t, p) > 0 for p in preds) >= 2 for t in y))
            for band, (lo, hi) in zip(area_results, bands, strict=True):
                idx = [i for i, t in enumerate(y) if lo <= t.area < hi]
                if idx:
                    hits = len(set(idx).intersection(matches(overlap, 0.5)[0]))
                    band.append((hits, len(idx), value))
            if len(y) > 1:
                multiple.append(value)
                merged += int(any(sum(intersection(t, p) > 0 for t in y) >= 2 for p in preds))
            small = {i for i, target in enumerate(y) if target.area < 100}
            small_count += len(small)
            small_hits += len(small.intersection(matches(overlap, 0.5)[0]))
        scores.append(np.asarray(f2s))
        counts.append(np.asarray([len(pred) for pred in result]))
        print(
            tag,
            "all-empty F2",
            len(empty) / len(rows),
            "positive F2",
            np.mean(positive),
            "positive predicted empty",
            positive_empty,
            len(positive),
            "split images",
            split,
        )
        for (lo, hi), band in zip(bands, area_results, strict=True):
            print(
                tag,
                "area",
                lo,
                hi,
                sum(x[0] for x in band),
                sum(x[1] for x in band),
                float(np.mean([x[2] for x in band])) if band else None,
                len(band),
            )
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
    if candidate.startswith("E04"):
        separated = counts[1] > counts[0]
        if separated.any():
            print(
                "separated images",
                separated.sum(),
                scores[0][separated].mean(),
                scores[1][separated].mean(),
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
    parser.add_argument("--historical", action="store_true")
    args = parser.parse_args()
    analyze(args.baseline, args.candidate, historical=args.historical)
