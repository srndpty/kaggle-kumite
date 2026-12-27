"""CNN の全候補で同じ入力幅を保ち、学習行だけから正規化量を求める。"""

from dataclasses import dataclass

import numpy as np
from design import CFG
from inputs import Images


def channels(bands: np.ndarray) -> np.ndarray:
    if bands.ndim != 4 or bands.shape[1:] != (2, 75, 75) or not np.isfinite(bands).all():
        raise ValueError("入力画像不正")
    with np.errstate(over="raise", invalid="raise"):
        return np.concatenate([bands, bands[:, 0:1] - bands[:, 1:2]], axis=1)


def checked_angle(angles: np.ndarray) -> np.ndarray:
    if np.isinf(angles).any() or np.any((angles < 0) | (angles > 90)):
        raise ValueError("角度不正")
    return angles[~np.isnan(angles)]


@dataclass(frozen=True)
class Scaling:
    mean: np.ndarray
    std: np.ndarray
    median_angle: float
    mean_angle: float
    std_angle: float


def check_positions(rows: Images, train: np.ndarray) -> None:
    if (
        train.ndim != 1
        or not len(train)
        or train.dtype.kind not in "iu"
        or np.unique(train).size != len(train)
        or train.min() < 0
        or train.max() >= len(rows.ids)
    ):
        raise ValueError("行位置不正")


def fit_scaling(rows: Images, train: np.ndarray) -> Scaling:
    check_positions(rows, train)
    pixels = channels(rows.bands[train])
    angles = checked_angle(rows.angles[train])
    if not len(angles):
        raise ValueError("観測角度なし")
    mu = pixels.mean(axis=(0, 2, 3), keepdims=True, dtype=np.float64)
    sigma = pixels.std(axis=(0, 2, 3), keepdims=True, dtype=np.float64)
    return Scaling(
        mu,
        np.where(sigma == 0, 1, sigma),
        float(np.median(angles)),
        float(angles.mean()),
        float(angles.std()) or 1.0,
    )


def transform(
    rows: Images, indices: np.ndarray, scaling: Scaling, recipe: str
) -> tuple[np.ndarray, np.ndarray]:
    check_positions(rows, indices)
    flags = CFG["recipes"][recipe]
    raw = rows.angles[indices]
    checked_angle(raw)
    angles = np.where(np.isnan(raw), scaling.median_angle, raw)
    x = ((channels(rows.bands[indices]) - scaling.mean) / scaling.std).astype(np.float32)
    aux = ((angles - scaling.mean_angle) / scaling.std_angle).astype(np.float32)[:, None]
    if not np.isfinite(x).all() or not np.isfinite(aux).all():
        raise ValueError("標準化結果が非有限")
    if not flags["image"]:
        x.fill(0)
    elif not flags["difference"]:
        x[:, 2] = 0
    if not flags["angle"]:
        aux.fill(0)
    return x, aux
