"""保存した区間 OOF から誤差と作文グループ単位の差を求める。"""

import argparse
import json
from collections import Counter, defaultdict

import numpy as np
from corpus import COMP, Essay, counts, macro_f1, pairs, read_corpus, splits
from run import assessor, saved_predictions
from sequence import CLASSES, SEED, Span

from kumite.quality_gates import verify_cv_run
from kumite.runs import RunStore


def diagnostics(essays: list[Essay], predictions: list[list[Span]]) -> dict[str, object]:
    sizes: Counter[str] = Counter()
    matched: Counter[str] = Counter()
    split, merged = 0, 0
    for essay, spans in zip(essays, predictions, strict=True):
        hits = {t for t, _ in pairs(essay.spans, spans)}
        for i, (_, start, end) in enumerate(essay.spans):
            length = end - start
            band = "1–9" if length < 10 else "10–49" if length < 50 else "50+"
            sizes[band] += 1
            matched[band] += int(i in hits)

        def overlaps(left: Span, right: Span) -> bool:
            return left[0] == right[0] and min(left[2], right[2]) > max(left[1], right[1])

        split += sum(sum(overlaps(t, p) for p in spans) > 1 for t in essay.spans)
        merged += sum(sum(overlaps(p, t) for t in essay.spans) > 1 for p in spans)
    return {
        "length": {band: [matched[band], size] for band, size in sizes.items()},
        "split": split,
        "merged": merged,
    }


def analyze(baseline: str, candidates: list[str]) -> dict[str, object]:
    essays, identity, _ = read_corpus()
    folds = splits(essays)
    assess = assessor(essays, identity, folds)
    store = RunStore(COMP)
    groups: dict[str, list[int]] = defaultdict(list)
    for i, essay in enumerate(essays):
        groups[essay.group].append(i)
    output: dict[str, object] = {}
    group_counts = {}
    for tag in dict.fromkeys([baseline, *candidates]):
        verify_cv_run(store, tag, assess)
        predictions = saved_predictions(store.artifact_path(tag, "oof.json"), essays)
        rows = np.stack([counts(e.spans, p) for e, p in zip(essays, predictions, strict=True)])
        group_counts[tag] = np.stack([rows[ids].sum(0) for ids in groups.values()])
        total = rows.sum(0)
        output[tag] = {
            "f1": macro_f1(total),
            "counts": dict(zip(CLASSES, total.tolist(), strict=True)),
            **diagnostics(essays, predictions),
        }
    for tag in candidates:
        rng = np.random.default_rng(SEED)
        deltas = []
        for _ in range(2000):
            sample = rng.integers(len(groups), size=len(groups))
            deltas.append(
                macro_f1(group_counts[tag][sample].sum(0))
                - macro_f1(group_counts[baseline][sample].sum(0))
            )
        output[f"{tag}-{baseline}"] = np.quantile(deltas, [0.025, 0.975]).tolist()
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("candidates", nargs="+")
    args = parser.parse_args()
    print(json.dumps(analyze(args.baseline, args.candidates), ensure_ascii=False, indent=2))
