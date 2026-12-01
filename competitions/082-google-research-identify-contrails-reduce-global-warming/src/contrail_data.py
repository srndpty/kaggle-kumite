"""衛星タイルの読み込みと学習・推論で共有する前処理。"""

from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np

SIZE = 256
TARGET = 4
BANDS = ("band_11.npy", "band_14.npy", "band_15.npy")
HARD = "human_pixel_masks.npy"
VOTES = "human_individual_masks.npy"
FRAMES = (3, 4, 5)


def checked_bytes(path: Path, digest: str) -> bytes:
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return payload


def array(payload: bytes) -> np.ndarray:
    return np.load(BytesIO(payload), allow_pickle=False)


def band_frames(payload: bytes) -> np.ndarray:
    value = array(payload)
    if value.shape != (SIZE, SIZE, 8) or not np.issubdtype(value.dtype, np.floating):
        raise ValueError("Invalid satellite band shape or dtype")
    with np.errstate(over="ignore"):
        frames = value[:, :, FRAMES].astype(np.float32)
    if not np.isfinite(frames).all():
        raise ValueError("Non-finite satellite band")
    return frames


def load_bands(directory: Path, fingerprints: dict[str, str] | None = None) -> np.ndarray:
    return np.stack(
        [
            band_frames(
                (directory / name).read_bytes()
                if fingerprints is None
                else checked_bytes(directory / name, fingerprints[name])
            )
            for name in BANDS
        ],
        axis=-1,
    )


def spectral(bands: np.ndarray, differences: bool) -> np.ndarray:
    if not differences:
        return bands
    b11, b14, b15 = (bands[..., i] for i in range(3))
    return np.stack((b15, b15 - b14, b14 - b11), axis=-1)


def features(
    bands: np.ndarray, normalization: list[list[float]], *, context: bool, differences: bool
) -> np.ndarray:
    stats = normalization_array(normalization)
    with np.errstate(over="ignore", invalid="ignore"):
        values = (spectral(bands, differences) - stats[0]) / stats[1]
    if not np.isfinite(values).all():
        raise ValueError("Non-finite normalized satellite features")
    if not context:
        values = np.repeat(values[:, :, TARGET - FRAMES[0] : TARGET - FRAMES[0] + 1], 3, axis=2)
    return np.ascontiguousarray(values.reshape(SIZE, SIZE, 9).transpose(2, 0, 1))


def normalization_array(normalization: list[list[float]]) -> np.ndarray:
    with np.errstate(over="ignore", under="ignore"):
        stats = np.asarray(normalization, dtype=np.float32)
    if stats.shape != (2, 3) or not np.isfinite(stats).all() or (stats[1] <= 0).any():
        raise ValueError("Invalid normalization statistics")
    return stats


def label(payload: bytes, *, soft: bool = False) -> np.ndarray:
    value = array(payload)
    if value.shape[:3] != (SIZE, SIZE, 1) or not np.isin(value, (0, 1)).all():
        raise ValueError("Invalid annotation shape or range")
    if soft and value.ndim == 4 and value.shape[3] > 0:
        return value[:, :, 0].mean(axis=-1, dtype=np.float32)
    if not soft and value.ndim == 3:
        return value[:, :, 0].astype(np.bool_)
    raise ValueError("Unexpected annotation dimensions")
