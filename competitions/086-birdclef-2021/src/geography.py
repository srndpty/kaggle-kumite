"""公開された録音地点と短い録音の座標による種別オッズ補正。"""

from collections.abc import Mapping, Sequence
from hashlib import sha256
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

RADIUS_KM = 750
PRIOR_STRENGTH = 100


def location_weights(
    directory: Path, training: Sequence[dict[str, str]], species: Sequence[str]
) -> tuple[dict[str, list[float]], dict[str, str]]:
    columns = {label: i for i, label in enumerate(species)}
    labels = np.array([columns[row["primary_label"]] for row in training])
    lat, lon = np.radians(
        coordinates([[float(row[key]) for row in training] for key in ("latitude", "longitude")])
    )
    global_prior = np.bincount(labels, minlength=len(species)) / len(labels)
    result: dict[str, list[float]] = {}
    digests: dict[str, str] = {}
    for site in ("COL", "COR", "SNE", "SSW"):
        path = directory / f"{site}_recording_location.txt"
        raw = path.read_bytes()
        digests[path.name] = sha256(raw).hexdigest()
        locations = dict(
            line.split(": ", maxsplit=1)
            for line in raw.decode("utf-8-sig").splitlines()
            if line.startswith(("Latitude: ", "Longitude: "))
        )
        lat0, lon0 = np.radians(
            coordinates([float(locations[key]) for key in ("Latitude", "Longitude")])
        )
        hav = (
            np.sin((lat - lat0) / 2) ** 2
            + np.cos(lat) * np.cos(lat0) * np.sin((lon - lon0) / 2) ** 2
        )
        nearby = 6371 * 2 * np.arcsin(np.sqrt(np.clip(hav, 0, 1))) <= RADIUS_KM
        counts = np.bincount(labels[nearby], minlength=len(species))
        local = (counts + PRIOR_STRENGTH * global_prior) / (nearby.sum() + PRIOR_STRENGTH)
        result[site] = (local / global_prior).tolist()
    return result, digests


def coordinates(values: list[float] | list[list[float]]) -> NDArray[np.float64]:
    coords = np.asarray(values, dtype=np.float64)
    if (
        not np.all(np.isfinite(coords))
        or np.any(np.abs(coords[0]) > 90)
        or np.any(np.abs(coords[1]) > 180)
    ):
        raise ValueError("Invalid latitude or longitude")
    return coords


def apply_prior(
    scores: NDArray[np.floating],
    sites: Sequence[str],
    weights: Mapping[str, Sequence[float]],
) -> NDArray[np.float32]:
    if (
        scores.ndim != 2
        or len(sites) != len(scores)
        or not np.all(np.isfinite(scores) & (scores >= 0) & (scores <= 1))
    ):
        raise ValueError("Invalid site probabilities")
    result = np.empty(scores.shape, dtype=np.float32)
    sites_array = np.asarray(sites)
    for site in set(sites):
        valid = sites_array == site
        ratio = np.asarray(weights[site], dtype=np.float64)
        if ratio.shape != (scores.shape[1],) or not np.all(np.isfinite(ratio) & (ratio > 0)):
            raise ValueError("Invalid location weights")
        p = scores[valid]
        result[valid] = p * ratio / (1 - p + p * ratio)
    return result
