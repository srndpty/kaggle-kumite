"""断片1・2の保存 OOF だけを使う事後診断。"""

from pathlib import Path

import numpy as np
from experiment import IDS, STORE, CVData, metrics, oof_name

from kumite.contracts import AnalysisManifest, verify_analysis_bundle, write_analysis_bundle
from kumite.provenance import file_sha256
from kumite.runs import RunStore

BINS = (0, 0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1)
THRESHOLDS = (0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6)
EPS = float(np.finfo(np.float32).eps)


def grouped(
    probability: np.ndarray, labels: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # 非負 float32 では符号なしビット表現の昇順が数値の昇順と一致する。
    if probability.dtype == np.float32 and not np.signbit(probability).any():
        bits = probability.view(np.uint32)
        lower = int(bits.min())
        width = int(bits.max()) - lower + 1
        if width <= min(64_000_000, max(1024, 2 * probability.size)):
            indices = bits - np.uint32(lower)
            total = np.bincount(indices, minlength=width)
            positives = np.bincount(indices[labels], minlength=width)
            present = np.flatnonzero(total)
            levels = (present.astype(np.uint32) + np.uint32(lower)).view(np.float32)
            return levels, total[present], positives[present]
    levels, inverse = np.unique(probability, return_inverse=True)
    total = np.bincount(inverse, minlength=len(levels))
    positives = np.bincount(inverse[labels], minlength=len(levels))
    return levels, total, positives


def describe(probability: np.ndarray, labels: np.ndarray, prior: float) -> dict[str, object]:
    if (
        probability.shape != labels.shape
        or labels.dtype != np.bool_
        or not labels.any()
        or labels.all()
        or not np.isfinite(probability).all()
        or probability.min() < 0
        or probability.max() > 1
    ):
        raise ValueError("事後診断には有効な確率と両クラスの教師が必要です")
    levels, total, positives = grouped(probability, labels)
    negatives = total - positives
    p = int(positives.sum())
    n = int(negatives.sum())
    descending_tp = np.cumsum(positives[::-1])
    descending_fp = np.cumsum(negatives[::-1])
    ascending_fp = np.cumsum(negatives)
    ap = np.sum((positives[::-1] / p) * descending_tp / (descending_tp + descending_fp))
    auc = np.sum((positives / p) * (ascending_fp - 0.5 * negatives) / n)
    clipped = np.clip(levels.astype(np.float64), EPS, 1 - EPS)
    loss = -np.sum(positives * np.log(clipped) + negatives * np.log1p(-clipped)) / (p + n)
    thresholds = {}
    for threshold in THRESHOLDS:
        first = int(np.searchsorted(levels, levels.dtype.type(threshold)))
        tp, fp = (
            (p, n)
            if first == 0
            else (
                (0, 0)
                if first == len(levels)
                else (int(descending_tp[-first - 1]), int(descending_fp[-first - 1]))
            )
        )
        thresholds[str(threshold)] = metrics(np.array([tp, tp + fp, p, p + n]))["f05"]

    bins = np.searchsorted(BINS, levels, side="right") - 1
    bins = np.minimum(bins, len(BINS) - 2)
    hist = {}
    for name, values in (("all", total), ("positive", positives), ("negative", negatives)):
        histogram = np.zeros(len(BINS) - 1, dtype=np.int64)
        np.add.at(histogram, bins, values)
        hist[name] = histogram.tolist()
    constants = {}
    for name, value in (("negative", 0.0), ("train_prior", prior), ("positive", 1.0)):
        constant = min(1 - EPS, max(EPS, value))
        constants[name] = {
            "probability": value,
            "ap": p / (p + n),
            "roc_auc": 0.5,
            "log_loss": float(-(p * np.log(constant) + n * np.log1p(-constant)) / (p + n)),
            "f05": {str(t): (5 * p / (5 * p + 4 * n) if value >= t else 0.0) for t in THRESHOLDS},
        }
    return {
        "histogram": hist,
        "ap": float(ap),
        "roc_auc": float(auc),
        "log_loss": float(loss),
        "f05": thresholds,
        "constants": constants,
    }


def compute(data: CVData, ids: tuple[str, ...], store: RunStore) -> dict[str, object]:
    cache: dict[tuple[str, str], dict[str, object]] = {}
    folds = {}
    for run_id in ids:
        fold_values = {}
        for fold, other in zip(IDS, reversed(IDS), strict=True):
            artifact = oof_name(fold)
            file = store.artifact_path(run_id, artifact)
            identity = (fold, store.record(run_id).artifacts[artifact])
            if identity not in cache:
                cache[identity] = describe(
                    np.load(file, mmap_mode="r", allow_pickle=False),
                    data.truth[fold],
                    float(data.truth[other].mean()),
                )
            fold_values[fold] = cache[identity]
        folds[run_id] = fold_values
        print(f"事後診断: {run_id}", flush=True)
    return folds


def bundle(
    data: CVData, ids: tuple[str, ...], root: Path, *, store: RunStore = STORE, verify: bool = False
) -> None:
    path = store.competition_dir / "review-diagnostics.json"
    comp = store.competition_dir.relative_to(root)
    names = ["review_diagnostics.py", "review_chain.py", "review_archive.py", "review_parity.py"]
    code = {
        (comp / "src" / name).as_posix(): file_sha256(root / comp / "src" / name) for name in names
    }

    def recompute(_: AnalysisManifest) -> dict[str, object]:
        return compute(data, ids, store)

    if verify:
        verify_analysis_bundle(
            path,
            cv_store=store,
            repo_root=root,
            recompute=recompute,
            require_level="analysis_reproduced",
        )
        return
    results = compute(data, ids, store)
    manifest = AnalysisManifest(
        "vesuvius-099-posthoc-cv",
        "099",
        {
            key: {oof_name(fold): store.record(key).artifacts[oof_name(fold)] for fold in IDS}
            for key in ids
        },
        code,
        {"basis": "cv_only", "bins": list(BINS), "thresholds": list(THRESHOLDS), "ids": list(ids)},
        results,
    )
    write_analysis_bundle(path, manifest)
    verify_analysis_bundle(path, cv_store=store, repo_root=root)
