"""BirdCLEF 2021 の５秒窓評価と場所をまたぐ閾値決定。"""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

THRESHOLDS = tuple(step / 20 for step in range(1, 20))
SITES = ("COR", "SSW")
NO_CALL = frozenset({"nocall"})


def window_bounds(seconds: int, sample_rate: int) -> tuple[int, int]:
    if seconds <= 0 or seconds % 5 or sample_rate <= 0:
        raise ValueError("Expected a positive five-second endpoint and sample rate")
    return (seconds - 5) * sample_rate, seconds * sample_rate


def read_window(
    waveform: NDArray[np.float32], seconds: int, sample_rate: int
) -> NDArray[np.float32]:
    if waveform.ndim != 1:
        raise ValueError("Expected mono audio")
    start, end = window_bounds(seconds, sample_rate)
    if start >= len(waveform):
        raise ValueError("Requested window starts after the recording")
    window = waveform[start:end]
    return np.pad(window, (0, end - start - len(window)))


def row_scores(
    truth: Sequence[frozenset[str]], predicted: Sequence[frozenset[str]]
) -> NDArray[np.float64]:
    if not truth or len(truth) != len(predicted):
        raise ValueError("Expected equally sized, nonempty label sequences")
    for labels in (*truth, *predicted):
        if not labels or ("nocall" in labels and labels != NO_CALL):
            raise ValueError("A row must contain species or the single nocall label")
    return np.array(
        [2 * len(a & b) / (len(a) + len(b)) for a, b in zip(truth, predicted, strict=True)],
        dtype=np.float64,
    )


def decode(
    scores: NDArray[np.floating],
    species: Sequence[str],
    threshold: float,
) -> list[frozenset[str]]:
    if not species or len(set(species)) != len(species) or "nocall" in species:
        raise ValueError("Expected unique species codes")
    if scores.ndim != 2 or scores.shape[1] != len(species):
        raise ValueError("Expected one probability column per species")
    if not 0 <= threshold <= 1 or not np.all(np.isfinite(scores) & (scores >= 0) & (scores <= 1)):
        raise ValueError("Invalid probability or threshold")
    return [
        frozenset(code for code, value in zip(species, row, strict=True) if value >= threshold)
        or NO_CALL
        for row in scores
    ]


def fit_threshold(
    scores: NDArray[np.floating], species: Sequence[str], truth: Sequence[frozenset[str]]
) -> float:
    return max(
        THRESHOLDS,
        key=lambda threshold: (
            float(row_scores(truth, decode(scores, species, threshold)).mean()),
            threshold,
        ),
    )


def assess_sites(
    scores: NDArray[np.floating],
    species: Sequence[str],
    truth: Sequence[frozenset[str]],
    sites: Sequence[str],
) -> tuple[tuple[float, ...], float, tuple[float, ...]]:
    if len(sites) != len(truth) or len(sites) != len(scores) or set(sites) != set(SITES):
        raise ValueError("Expected aligned rows covering COR and SSW")
    site_array = np.asarray(sites)
    fold_scores: list[float] = []
    thresholds: list[float] = []
    all_scores = np.empty(len(sites), dtype=np.float64)
    for site in SITES:
        valid = site_array == site
        train_labels = [labels for labels, flag in zip(truth, valid, strict=True) if not flag]
        valid_labels = [labels for labels, flag in zip(truth, valid, strict=True) if flag]
        threshold = fit_threshold(scores[~valid], species, train_labels)
        fold = row_scores(valid_labels, decode(scores[valid], species, threshold))
        all_scores[valid] = fold
        fold_scores.append(float(fold.mean()))
        thresholds.append(threshold)
    return tuple(fold_scores), float(all_scores.mean()), tuple(thresholds)
