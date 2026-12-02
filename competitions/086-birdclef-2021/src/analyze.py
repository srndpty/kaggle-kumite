"""選定後に５秒窓の誤りを場所・鳴き声数別に集計する。"""

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict

import numpy as np
from evaluation import NO_CALL, SITES, decode, row_scores
from train import COMP, Dataset

from kumite.bootstrap import group_bootstrap_diff
from kumite.quality_gates import verify_cv_run
from kumite.runs import RunStore


def run_predictions(store: RunStore, data: Dataset, run_id: str) -> list[frozenset[str]]:
    verify_cv_run(store, run_id, data.assess)
    scores = np.load(store.artifact_path(run_id, "oof.npy"), allow_pickle=False)
    thresholds = json.loads(store.artifact_path(run_id, "thresholds.json").read_text())
    predictions = [NO_CALL] * len(data.windows)
    for site, threshold in zip(SITES, thresholds, strict=True):
        indices = [i for i, window in enumerate(data.windows) if window.site == site]
        decoded = decode(scores[indices], data.species, threshold)
        for index, labels in zip(indices, decoded, strict=True):
            predictions[index] = labels
    return predictions


def summarize(
    truth: Sequence[frozenset[str]], predicted: Sequence[frozenset[str]]
) -> dict[str, float | int | None]:
    misses = sum(len(t - p - NO_CALL) for t, p in zip(truth, predicted, strict=True))
    false_positives = sum(len(p - t - NO_CALL) for t, p in zip(truth, predicted, strict=True))
    positives = sum(len(labels - NO_CALL) for labels in truth)
    return {
        "windows": len(truth),
        "row_mean_f1": float(row_scores(truth, predicted).mean()) if truth else None,
        "bird_recall": (positives - misses) / positives if positives else None,
        "missed_species": misses,
        "false_positive_species": false_positives,
    }


def compare(
    store: RunStore, data: Dataset, baseline_id: str, candidate_id: str
) -> dict[str, object]:
    baseline = run_predictions(store, data, baseline_id)
    candidate = run_predictions(store, data, candidate_id)
    groups = np.array([f"{w.site}/{w.audio_id}" for w in data.windows])
    delta = group_bootstrap_diff(
        row_scores(data.truth, baseline),
        row_scores(data.truth, candidate),
        groups,
        transform=np.asarray,
    )
    result: dict[str, object] = {"recording_bootstrap": asdict(delta)}
    kinds = ["nocall" if t == NO_CALL else "single" if len(t) == 1 else "multi" for t in data.truth]
    for site in SITES:
        for kind in ("nocall", "single", "multi"):
            indices = [i for i, w in enumerate(data.windows) if w.site == site and kinds[i] == kind]
            truth = [data.truth[i] for i in indices]
            result[f"{site}/{kind}"] = {
                "baseline": summarize(truth, [baseline[i] for i in indices]),
                "candidate": summarize(truth, [candidate[i] for i in indices]),
            }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    args = parser.parse_args()
    print(json.dumps(compare(RunStore(COMP), Dataset(), args.baseline, args.candidate), indent=2))


if __name__ == "__main__":
    main()
