"""保存 OOF とチェックポイントによる順位・閾値・学習適合度診断。"""

import json
from collections import Counter
from io import BytesIO

import numpy as np
import torch
from evaluation import NO_CALL, SITES, decode, row_scores
from model import SAMPLES, build_model, predict, read_mono
from numpy.typing import NDArray
from train import COMP, Dataset

from kumite.provenance import checked_bytes
from kumite.quality_gates import verify_cv_run
from kumite.runs import RunStore

RUNS = ("E00", "E01", "E02", "E03", "E04-final")
TOP_K = (1, 5, 10, 20)
DEVICE = torch.device("cpu")


def rank_summary(
    scores: NDArray[np.float32], truth: list[frozenset[str]], species: list[str]
) -> dict[str, object]:
    order = np.argsort(-scores, axis=1, kind="stable")
    columns = {code: i for i, code in enumerate(species)}
    positives = [(i, codes) for i, codes in enumerate(truth) if codes != NO_CALL]
    actual = Counter(code for _, codes in positives for code in codes)
    ranked = [species[i] for i in order[:, 0]]
    most_predicted = Counter(ranked)
    comparisons: dict[str, Counter[str]] = {}
    for i, codes in positives:
        for code in codes:
            comparisons.setdefault(code, Counter())[ranked[i]] += 1

    def quantiles(values: list[float] | NDArray[np.float32]) -> list[float]:
        return np.quantile(values, [0, 0.25, 0.5, 0.75, 0.9, 0.99, 1]).tolist()

    sensitivity = {}
    for threshold in (0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.1, 0.2, 0.5, 0.95):
        predictions = decode(scores, species, threshold)
        sensitivity[str(threshold)] = {
            "f1": float(row_scores(truth, predictions).mean()),
            "bird_windows": sum(labels != NO_CALL for labels in predictions),
            "species_counts": dict(
                Counter(code for labels in predictions for code in labels - NO_CALL)
            ),
        }
    return {
        "windows": len(truth),
        "positive_windows": len(positives),
        "top_k_hits": {
            k: sum(bool({species[j] for j in order[i, :k]} & codes) for i, codes in positives)
            for k in TOP_K
        },
        "max_probability_quantiles": quantiles(scores.max(axis=1)),
        "true_species_probability_quantiles": quantiles(
            [float(scores[i, columns[code]]) for i, codes in positives for code in codes]
        ),
        "species_frequency": {
            code: {"truth": actual[code], "top1": most_predicted[code]} for code in species
        },
        "top1_by_true_species": comparisons,
        "thresholds": sensitivity,
    }


def main() -> None:
    torch.set_num_threads(4)
    data = Dataset()
    store = RunStore(COMP)
    first_by_species = {}
    for meta, path in zip(data.training, data.paths, strict=True):
        first_by_species.setdefault(meta["primary_label"], path)
    clips = []
    for code in data.species:
        path = first_by_species[code]
        wave = read_mono(path, digest=data.fingerprints[path])
        start = max(0, (len(wave) - SAMPLES) // 2)
        window = wave[start : start + SAMPLES]
        clips.append(np.pad(window, (0, SAMPLES - len(window))))
    inputs = np.stack(clips)
    fitting: dict[str, dict[str, int]] = {}
    report: dict[str, object] = {"teacher_counts": data.teacher_counts}
    for run in RUNS:
        record = verify_cv_run(store, run, data.assess)
        digest = record.artifacts["weights.pt"]
        if digest not in fitting:
            model = build_model(len(data.species)).eval()
            payload = checked_bytes(store.artifact_path(run, "weights.pt"), digest)
            model.load_state_dict(
                torch.load(BytesIO(payload), map_location=DEVICE, weights_only=True)
            )
            ordered = np.argsort(-predict(model, inputs, DEVICE), axis=1, kind="stable")
            targets = np.arange(len(data.species))[:, None]
            fitting[digest] = {
                "recordings": len(targets),
                "top1": int((ordered[:, :1] == targets).any(axis=1).sum()),
                "top5": int((ordered[:, :5] == targets).any(axis=1).sum()),
            }
        scores = np.load(store.artifact_path(run, "oof.npy"), allow_pickle=False)
        summary: dict[str, object] = {"training_fit": fitting[digest]}
        for site in (*SITES, "all"):
            indices = [i for i, w in enumerate(data.windows) if site == "all" or w.site == site]
            summary[site] = rank_summary(
                scores[indices], [data.truth[i] for i in indices], data.species
            )
        report[run] = summary
    dest = COMP / "outputs" / "review-diagnostics.json"
    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(dest)


if __name__ == "__main__":
    main()
