"""公式 JSON と提出見本のスキーマ、ID、原順。"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from kumite.provenance import array_sha256, file_sha256

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "data/processed"
SAMPLE = "sample_submission.csv"
TARGET = "is_iceberg"
NAMES = ("train.json", "test.json", SAMPLE)
ARCHIVES = {
    "train.json.7z": "990c8c1ffe4f54208eed042264056d03501ba1ff081ba3279efe3d5a9a4ba06d",
    "test.json.7z": "5ff4b958eeaee8d949ad1aa06985a9acddeeae6e28a2a32bd93e6886b0d1e01f",
    "sample_submission.csv.7z": "4db3036e75cb681700b35bc8f3d5163c8c885d4cdf6fd9b31a7b9108e35c08c3",
}


@dataclass(frozen=True)
class Images:
    ids: np.ndarray
    bands: np.ndarray
    angles: np.ndarray
    labels: np.ndarray | None

    def identity(self) -> dict[str, str]:
        values = {"ids": self.ids, "bands": self.bands, "angles": self.angles}
        if self.labels is not None:
            values[TARGET] = self.labels
        return {k: array_sha256(v) for k, v in values.items()}


def file_hashes() -> dict[str, str]:
    archives = {name: file_sha256(DATA / name) for name in ARCHIVES}
    if archives != ARCHIVES:
        raise ValueError("Phase 2A の原本と不一致")
    return {**archives, **{name: file_sha256(RAW / name) for name in NAMES}}


def parse(records: list[dict[str, object]], *, training: bool) -> Images:
    keys = {"id", "band_1", "band_2", "inc_angle"}
    if training:
        keys.add(TARGET)
    n = len(records)
    if not n:
        raise ValueError("空のデータ")
    ids: list[str] = []
    bands = np.empty((n, 2, 75, 75), dtype=np.float32)
    angles = np.full(n, np.nan)
    labels = np.empty(n, dtype=np.int64) if training else None
    for i, row in enumerate(records):
        if set(row) != keys:
            raise ValueError(f"列が不一致: {i}")
        uid = row["id"]
        if not isinstance(uid, str) or not uid.strip() or uid.strip() != uid:
            raise ValueError("ID 不正")
        ids.append(uid)
        angle = row["inc_angle"]
        if angle != "na":
            if (
                isinstance(angle, bool)
                or not isinstance(angle, (int, float))
                or not 0 <= angle <= 90
            ):
                raise ValueError("入射角不正")
            angles[i] = angle
        if labels is not None:
            y = row[TARGET]
            if type(y) is not int or y not in (0, 1):
                raise ValueError("ラベル不正")
            labels[i] = y
        for j, name in enumerate(("band_1", "band_2")):
            values = row[name]
            if not isinstance(values, list) or any(type(v) not in (float, int) for v in values):
                raise ValueError(f"画素型不正: {uid}/{name}")
            band = np.asarray(values)
            if band.shape != (5625,) or band.dtype.kind not in "fiu" or not np.isfinite(band).all():
                raise ValueError(f"画素不正: {uid}/{name}")
            bands[i, j] = band.reshape(75, 75)
    if len(set(ids)) != n or not np.isfinite(bands).all():
        raise ValueError("ID 重複または float32 変換異常")
    return Images(np.array(ids), bands, angles, labels)


def read_images(*, training: bool) -> Images:
    name = "train.json" if training else "test.json"
    with (RAW / name).open(encoding="utf-8") as f:
        return parse(json.load(f), training=training)


def validate_submission(frame: pd.DataFrame, ids: np.ndarray) -> None:
    if list(frame) != ["id", TARGET] or not np.array_equal(frame["id"].to_numpy(), ids):
        raise ValueError("提出列または ID 順が不一致")
    if not frame["id"].is_unique or frame.empty:
        raise ValueError("提出 ID 重複または空")
    validate_probability(frame[TARGET].to_numpy(), len(ids))


def validate_probability(p: np.ndarray, n: int) -> None:
    if (
        n <= 0
        or p.shape != (n,)
        or p.dtype.kind not in "fiu"
        or not np.isfinite(p).all()
        or ((p < 0) | (p > 1)).any()
    ):
        raise ValueError("確率の形状・範囲・有限性が不正")
