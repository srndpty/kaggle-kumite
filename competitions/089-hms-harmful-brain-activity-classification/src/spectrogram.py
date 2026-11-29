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
TEST_OFFSET = 0.0
FREQUENCIES = tuple(
    [
        "0.59",
        "0.78",
        "0.98",
        "1.17",
        "1.37",
        "1.56",
        "1.76",
        "1.95",
        "2.15",
        "2.34",
        "2.54",
        "2.73",
        "2.93",
        "3.13",
        "3.32",
        "3.52",
        "3.71",
        "3.91",
        "4.1",
        "4.3",
        "4.49",
        "4.69",
        "4.88",
        "5.08",
        "5.27",
        "5.47",
        "5.66",
        "5.86",
        "6.05",
        "6.25",
        "6.45",
        "6.64",
        "6.84",
        "7.03",
        "7.23",
        "7.42",
        "7.62",
        "7.81",
        "8.01",
        "8.2",
        "8.4",
        "8.59",
        "8.79",
        "8.98",
        "9.18",
        "9.38",
        "9.57",
        "9.77",
        "9.96",
        "10.16",
        "10.35",
        "10.55",
        "10.74",
        "10.94",
        "11.13",
        "11.33",
        "11.52",
        "11.72",
        "11.91",
        "12.11",
        "12.3",
        "12.5",
        "12.7",
        "12.89",
        "13.09",
        "13.28",
        "13.48",
        "13.67",
        "13.87",
        "14.06",
        "14.26",
        "14.45",
        "14.65",
        "14.84",
        "15.04",
        "15.23",
        "15.43",
        "15.63",
        "15.82",
        "16.02",
        "16.21",
        "16.41",
        "16.6",
        "16.8",
        "16.99",
        "17.19",
        "17.38",
        "17.58",
        "17.77",
        "17.97",
        "18.16",
        "18.36",
        "18.55",
        "18.75",
        "18.95",
        "19.14",
        "19.34",
        "19.53",
        "19.73",
        "19.92",
    ]
)


def representatives(rows: pl.DataFrame) -> pl.DataFrame:
    if rows.select(*WINDOW, "patient_id").null_count().row(0) != (0,) * 5:
        raise ValueError("窓キーまたは患者 ID が欠損しています")
    targets(rows.select(*VOTES).to_numpy())
    offsets = rows.select(WINDOW[1], WINDOW[3]).to_numpy()
    if not np.isfinite(offsets).all() or (offsets < 0).any():
        raise ValueError("オフセットが不正です")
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


def crop(frame: pl.DataFrame, offset: float) -> np.ndarray:
    time = frame["time"].to_numpy().astype(np.float64)
    if not len(time):
        raise ValueError("スペクトログラムが空です")
    if (
        not np.isfinite(time).all()
        or not np.isfinite(offset)
        or offset < 0
        or np.any(np.diff(time) <= 0)
    ):
        raise ValueError("時刻は有限かつ昇順である必要があります")
    keep = (time >= offset) & (time < offset + 600)
    if not keep.any():
        raise ValueError("クロップ範囲内に観測がありません")
    index = np.floor((time[keep] - offset) / 2).astype(int)
    if len(set(index)) != len(index):
        raise ValueError("同一の２秒区間に複数の行があります")
    result = np.full((4, 100, FRAMES), np.nan, dtype=np.float32)
    for channel, region in enumerate(REGIONS):
        cols = [f"{region}_{frequency}" for frequency in FREQUENCIES]
        if {c for c in frame.columns if c.startswith(region + "_")} != set(cols):
            raise ValueError(f"{region} の周波数座標が公式スキーマと一致しません")
        values = frame.select(cols).to_numpy()[keep].astype(np.float32)
        valid = np.isfinite(values) & (values >= 0)
        result[channel][:, index] = np.log1p(np.where(valid, values, np.nan)).T
    if np.isnan(result).all():
        raise ValueError("クロップの全領域が欠損しています")
    return result


def load_crop(path: Path, offset: float) -> np.ndarray:
    return crop(pl.read_parquet(path), offset)


def targets(votes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    totals = votes.sum(axis=1)
    if (
        not np.isfinite(votes).all()
        or (votes < 0).any()
        or (votes != np.floor(votes)).any()
        or (totals <= 0).any()
    ):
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
