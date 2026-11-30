"""保存 OOF を公開仕様の参照採点で検証し、単語タグの誤差を集計する。"""

import json
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np
from corpus import COMP, counts, macro_f1, read_corpus, splits
from run import MODELS, assessor, saved_predictions
from sequence import CLASSES, N_TAGS, Span, decode_tags, featurize, infer_spans

from kumite.quality_gates import verify_cv_run
from kumite.runs import RunStore


def reference_counts(truth: list[Span], predicted: list[Span]) -> np.ndarray:
    """公開仕様の集合演算と、README に明記した競合順で採点する。"""
    tally = np.zeros((len(CLASSES), 3), dtype=np.int64)
    targets = [set(range(start, stop)) for _, start, stop in truth]
    proposals = [set(range(start, stop)) for _, start, stop in predicted]
    for kind in {span[0] for span in truth + predicted}:
        ts = [i for i, span in enumerate(truth) if span[0] == kind]
        ps = [i for i, span in enumerate(predicted) if span[0] == kind]
        eligible = {}
        for t, p in product(ts, ps):
            shared = len(targets[t] & proposals[p])
            if 2 * shared >= len(targets[t]) and 2 * shared >= len(proposals[p]):
                ratios = (Fraction(shared, len(targets[t])), Fraction(shared, len(proposals[p])))
                eligible[t, p] = min(ratios), max(ratios)
        tp = 0
        while eligible:
            t, p = max(
                eligible,
                key=lambda edge: (eligible[edge][1], eligible[edge][0], -edge[0], -edge[1]),
            )
            tp += 1
            eligible = {(a, b): rank for (a, b), rank in eligible.items() if a != t and b != p}
        tally[kind] = tp, len(ps) - tp, len(ts) - tp
    return tally


def update_tokens(matrix: np.ndarray, labels: np.ndarray, tags: np.ndarray) -> list[int]:
    np.add.at(matrix, (labels, tags), 1)
    invalid = (tags > 0) & (tags % 2 == 0)
    if len(tags) > 1:
        invalid[1:] &= (tags[:-1] != tags[1:]) & (tags[:-1] != tags[1:] - 1)
    return [int(invalid.sum()), len(tags)]


def summarize_tokens(matrix: np.ndarray, invalid: list[int]) -> dict[str, object]:
    tp = matrix.diagonal()
    actual, predicted = matrix.sum(axis=1), matrix.sum(axis=0)
    denom = actual + predicted
    return {
        "macro_f1_including_O": float(
            np.divide(2 * tp, denom, out=np.zeros(N_TAGS), where=denom > 0).mean()
        ),
        "B_recall": float(tp[1::2].sum() / actual[1::2].sum()),
        "I_recall": float(tp[2::2].sum() / actual[2::2].sum()),
        "illegal_tags": invalid[0],
        "tokens": invalid[1],
        "illegal_rate": invalid[0] / invalid[1],
    }


def audit() -> dict[str, object]:
    essays, identity, eda = read_corpus()
    folds = splits(essays)
    store = RunStore(COMP)
    assess = assessor(essays, identity, folds)
    output: dict[str, object] = {
        "essays": len(essays),
        "rejected_by_reason": eda["rejected_by_reason"],
        "data_hash": identity,
        "character_boundary_disagreements": eda["character_boundary_disagreements"],
    }
    reports: dict[str, object] = {}
    for line in store.log_path.read_text(encoding="utf-8").splitlines():
        tag = json.loads(line)["run_id"]
        verify_cv_run(store, tag, assess)
        predicted = saved_predictions(store.artifact_path(tag, "oof.json"), essays)
        total = np.zeros((len(CLASSES), 3), dtype=np.int64)
        for item, spans in zip(essays, predicted, strict=True):
            reference = reference_counts(item.spans, spans)
            if not np.array_equal(reference, counts(item.spans, spans)):
                raise ValueError(f"参照 scorer と不一致: {tag}/{item.key}")
            total += reference
        reports[tag] = dict(zip(CLASSES, total.tolist(), strict=True))
        print("reference", tag, flush=True)
    output["reference_tp_fp_fn"] = reports

    tokens = {}
    for tag, variant in (("E00-final", "E00"), ("E03-final", "E03")):
        modes = (variant, "E01") if variant == "E00" else (variant,)
        matrices = {mode: np.zeros((N_TAGS, N_TAGS), dtype=np.int64) for mode in modes}
        invalid = {mode: [0, 0] for mode in modes}
        expected = saved_predictions(store.artifact_path(tag, "oof.json"), essays)
        corrected = np.zeros((len(CLASSES), 3), dtype=np.int64)
        changed = 0
        previous_e04 = saved_predictions(store.artifact_path("E04-final", "oof.json"), essays)
        for fold, model in enumerate(MODELS):
            with np.load(store.artifact_path(tag, model), allow_pickle=False) as weights:
                coef, intercept = weights["coef"], weights["intercept"]
            for i in np.flatnonzero(folds == fold):
                item = essays[i]
                scores = featurize([item.text], variant) @ coef.T + intercept
                if infer_spans(scores, variant) != expected[i]:
                    raise ValueError(f"保存 OOF と再推論が不一致: {tag}/{item.key}")
                for mode in modes:
                    tags = decode_tags(scores, constrained=mode == "E01")
                    delta = update_tokens(matrices[mode], item.labels, tags)
                    invalid[mode] = [a + b for a, b in zip(invalid[mode], delta, strict=True)]
                if variant == "E00":
                    revised = infer_spans(scores, "E04")
                    changed += revised != previous_e04[i]
                    corrected += counts(item.spans, revised)
        for mode in modes:
            tokens[mode] = summarize_tokens(matrices[mode], invalid[mode])
        if variant == "E00":
            output["corrected_e04"] = {"macro_f1": macro_f1(corrected), "changed_essays": changed}
    output["tokens"] = tokens
    return output


if __name__ == "__main__":
    path = Path(COMP / "outputs/review-audit.json")
    path.write_text(json.dumps(audit(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
