"""確定済み OOF の比較ペアと録音グループ bootstrap。"""

import json
from functools import partial

import numpy as np
from dataset import Dataset
from evaluation import auc_columns
from numpy.typing import NDArray
from scipy.stats import rankdata
from train import COMP, ROOT, assess

from kumite.quality_gates import verify_cv_run
from kumite.runs import RunStore

RUNS = ("E00", "E01", "E02", "E03", "E04-final")


def pairs(positive: NDArray[np.float32], negative: NDArray[np.float32]) -> tuple[float, int]:
    n = len(positive) * len(negative)
    comparison = positive[:, None] - negative
    return float((comparison > 0).sum() + 0.5 * (comparison == 0).sum()), n


def ratio(wins: float, total: int) -> float | None:
    return wins / total if total else None


def decompose(
    data: Dataset, scores: NDArray[np.float32], *, strong: bool
) -> dict[str, dict[str, object]]:
    result: dict[str, dict[str, object]] = {}
    focal = data.focal_targets.sum(axis=0)
    for col, code in enumerate(data.species):
        y, p = data.targets[:, col], scores[:, col]
        positives = [p[y & (data.folds == f)] for f in range(3)]
        negatives = [p[~y & (data.folds == f)] for f in range(3)]
        matrix = [[pairs(a, b) for b in negatives] for a in positives]
        diag = [matrix[f][f] for f in range(3)]
        cross = [matrix[i][j] for i in range(3) for j in range(3) if i != j]
        dw, dn = map(sum, zip(*diag, strict=True))
        cw, cn = map(sum, zip(*cross, strict=True))
        training = [
            int(focal[col]) + (int(y[data.folds != f].sum()) if strong else 0) for f in range(3)
        ]
        missing = [matrix[i][j] for i in range(3) if not training[i] for j in range(3)]
        mw, mn = map(sum, zip(*missing, strict=True)) if missing else (0.0, 0)
        result[code] = {
            "pair_auc": [[ratio(w, n) for w, n in row] for row in matrix],
            "pair_count": [[n for _, n in row] for row in matrix],
            "pooled": ratio(dw + cw, int(dn + cn)),
            "within": ratio(dw, int(dn)),
            "cross": ratio(cw, int(cn)),
            "no_training_positive": ratio(mw, int(mn)),
            "training_positive": training,
            "validation_positive": [len(values) for values in positives],
            "positive_score_quantiles": [
                np.quantile(v, [0.1, 0.5, 0.9]).tolist() if len(v) else None for v in positives
            ],
            "negative_score_quantiles": [
                np.quantile(v, [0.1, 0.5, 0.9]).tolist() if len(v) else None for v in negatives
            ],
        }
    exact = auc_columns(data.targets, scores)
    for i, value in enumerate(result.values()):
        expected = exact[i]
        pooled = value["pooled"]
        assert pooled is None or isinstance(pooled, float)
        if (np.isfinite(expected) and (pooled is None or not np.isclose(expected, pooled))) or (
            not np.isfinite(expected) and pooled is not None
        ):
            raise AssertionError("AUC pair decomposition differs from official scorer")
    return result


def bootstrap(data: Dataset, all_scores: dict[str, NDArray[np.float32]]) -> dict[str, object]:
    grouped: dict[str, list[int]] = {}
    for i, window in enumerate(data.windows):
        grouped.setdefault(data.groups[window.path], []).append(i)
    groups = list(grouped.values())
    rng = np.random.default_rng(42)
    differences: list[tuple[float, float]] = []
    class_counts = []
    for _ in range(1000):
        draw = rng.integers(len(groups), size=len(groups))
        indices = [i for group in draw for i in groups[group]]
        y = data.targets[indices]
        mask = y.any(axis=0) & (~y).any(axis=0)
        n = y[:, mask].sum(axis=0)
        if not len(n):
            continue

        prepared = y[:, mask]
        values = []
        for run in ("E02", "E03", "E04-final"):
            ranks = rankdata(all_scores[run][indices][:, mask], axis=0)
            values.append(
                float(
                    (((ranks * prepared).sum(axis=0) - n * (n + 1) / 2) / (n * (len(y) - n))).mean()
                )
            )
        base, parent, candidate = values
        differences.append((parent - base, candidate - parent))
        class_counts.append(len(n))
    bounds = np.quantile(differences, [0.025, 0.975], axis=0).T.tolist()
    return {
        "replicates": len(differences),
        "classes_range": [min(class_counts), max(class_counts)],
        "E03-E02": bounds[0],
        "E04-E03": bounds[1],
    }


def main() -> None:
    data = Dataset(ROOT)
    store = RunStore(COMP)
    scores = {}
    result = {}
    for run in RUNS:
        record = verify_cv_run(store, run, partial(assess, data))
        scores[run] = np.load(store.artifact_path(run, "oof.npy"), allow_pickle=False)
        result[run] = decompose(data, scores[run], strong=bool(record.params["strong"]))
    path = COMP / "outputs" / "review-oof.json"
    path.write_text(
        json.dumps({"runs": result, "bootstrap": bootstrap(data, scores)}, indent=2),
        encoding="utf-8",
    )
    print(path)


if __name__ == "__main__":
    main()
