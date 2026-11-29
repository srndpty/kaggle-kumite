"""公式スペクトログラムの時間窓と領域を揃える。"""

from pathlib import Path

import numpy as np
import polars as pl

VOTES = ("seizure_vote", "lpd_vote", "gpd_vote", "lrda_vote", "grda_vote", "other_vote")
WINDOW = (
    "eeg_id",
    "eeg_label_offset_seconds",
    "spectrogram_id",
    "spectrogram_label_offset_seconds",
)
REGIONS = ("LL", "RL", "LP", "RP")
FRAMES = 300


def representatives(rows: pl.DataFrame) -> pl.DataFrame:
    if rows.select(*WINDOW, "patient_id").null_count().row(0) != (0,) * 5:
        raise ValueError("窓キーまたは患者 ID が欠損しています")
    if (
        rows.group_by("eeg_id")
        .agg(pl.col("patient_id").n_unique())
        .filter(pl.col("patient_id") != 1)
        .height
    ):
        raise ValueError("EEG と患者の対応が一意ではありません")
    keys = (
        rows.select(*WINDOW, "patient_id")
        .sort(WINDOW)
        .unique("eeg_id", keep="first", maintain_order=True)
    )
    return keys.join(
        rows.group_by(*WINDOW).agg(pl.col(*VOTES).sum()),
        on=WINDOW,
        validate="1:1",
        maintain_order="left",
    )


def crop(frame: pl.DataFrame, offset: float | None) -> np.ndarray:
    time = frame["time"].to_numpy()
    if not len(time):
        raise ValueError("スペクトログラムが空です")
    first = float(time[0]) if offset is None else offset
    if not np.isfinite(time).all() or not np.isfinite(first) or np.any(np.diff(time) <= 0):
        raise ValueError("時刻は有限かつ昇順である必要があります")
    keep = (time >= first) & (time < first + 600)
    index = np.floor((time[keep] - first) / 2).astype(int)
    if len(set(index)) != len(index):
        raise ValueError("同一の２秒区間に複数の行があります")
    result = np.full((4, 100, FRAMES), np.nan, dtype=np.float32)
    for channel, region in enumerate(REGIONS):
        cols = sorted(
            (c for c in frame.columns if c.startswith(region + "_")),
            key=lambda name: float(name.split("_")[1]),
        )
        if len(cols) != 100:
            raise ValueError(f"{region} の周波数列が100本ありません")
        values = frame.select(cols).to_numpy()[keep].astype(np.float32)
        valid = np.isfinite(values) & (values >= 0)
        result[channel][:, index] = np.log1p(np.where(valid, values, np.nan)).T
    return result


def load_crop(path: Path, offset: float | None) -> np.ndarray:
    return crop(pl.read_parquet(path), offset)


def targets(votes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    totals = votes.sum(axis=1)
    if not np.isfinite(votes).all() or (votes < 0).any() or (totals <= 0).any():
        raise ValueError("票数が不正です")
    return votes / totals[:, None], totals


def kl_rows(target: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    if (
        target.shape != prediction.shape
        or target.ndim != 2
        or target.shape[1] != len(VOTES)
        or not np.isfinite(prediction).all()
        or (prediction < 0).any()
        or not np.allclose(prediction.sum(axis=1), 1, rtol=0, atol=1e-6)
    ):
        raise ValueError("確率の形状・値域・行和が不正です")
    log_target = np.log(np.where(target > 0, target, 1))
    return (target * (log_target - np.log(np.clip(prediction.astype(float), 1e-15, 1)))).sum(axis=1)
