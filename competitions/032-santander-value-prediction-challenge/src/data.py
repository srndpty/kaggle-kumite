"""#032 Santander Value Prediction のデータ読み込み。

原本は P0 で取得したファイルの SHA-256 に固定する。読み込むたびに、ハッシュを取ったバイト列そのものを
解析する（ハッシュの確認後にファイルが差し替わっても、別の内容を読まない）。
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from kumite.checks import validate_regression

COMPETITION_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = COMPETITION_DIR / "data"

# P0（2026-12-22）に Kaggle から取得した原本
EXPECTED_SHA256 = {
    "train.csv": "05ac3a26b898f46bfc9ad2ae03b4a2d8aed2a6ebb67b30331ecf98d992bf966a",
    "test.csv": "50685c028637b019b328cd50c6acf416cfe87f30aab2cd6b5a66d16ade923ee4",
    "sample_submission.csv": "1136e4d7038b5255b3b1ca8759c695a98a2185a27908355543ffceae71814f64",
}


@dataclass(frozen=True)
class Dataset:
    train_x: np.ndarray  # (n_train, n_col) float64
    y: np.ndarray  # (n_train,) float64。元の尺度の target
    test_x: np.ndarray  # (n_test, n_col) float64
    train_ids: np.ndarray
    test_ids: np.ndarray
    sample_ids: (
        np.ndarray
    )  # sample_submission.csv の並び。test_ids と同じことを読み込み時に確かめる
    columns: tuple[str, ...]
    data_hash: str

    @property
    def n_train(self) -> int:
        return len(self.train_x)

    def all_features(self) -> np.ndarray:
        """train、test の順に縦に並べた特徴量。target は含まない。"""
        return np.vstack([self.train_x, self.test_x])


def read_verified(path: Path, expected_sha256: str) -> bytes:
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != expected_sha256:
        raise ValueError(f"{path.name} の SHA-256 {actual} が期待値 {expected_sha256} と違います")
    return raw


def check_features(x: np.ndarray, name: str) -> None:
    if not np.isfinite(x).all():
        raise ValueError(f"{name}: NaN/Inf があります")
    if (x < 0).any():
        raise ValueError(f"{name}: 負の値があります")


def check_submission_ids(test_ids: np.ndarray, sample_ids: np.ndarray) -> dict[str, object]:
    """test.csv の ID が一意で、sample_submission.csv と同じ並びであることを確かめる。"""
    if len(np.unique(test_ids)) != len(test_ids):
        raise ValueError("test の ID が重複しています")
    if not np.array_equal(test_ids, sample_ids):
        raise ValueError("test の ID の並びが sample_submission と違います")
    return {"n_ids": len(test_ids)}


def parse_dataset(train_raw: bytes, test_raw: bytes, sample_raw: bytes, data_hash: str) -> Dataset:
    head = train_raw[: train_raw.index(b"\n")].decode("utf-8").strip().split(",")
    if head[:2] != ["ID", "target"]:
        raise ValueError(f"train の先頭の列が想定と違います: {head[:2]}")
    columns = head[2:]
    types: dict[str, type[pl.DataType]] = {"ID": pl.String, **dict.fromkeys(columns, pl.Float64)}
    train = pl.read_csv(io.BytesIO(train_raw), schema_overrides={**types, "target": pl.Float64})
    test = pl.read_csv(io.BytesIO(test_raw), schema_overrides=types)
    if test.columns != ["ID", *columns]:
        raise ValueError("test の列が train と違います")
    sample = pl.read_csv(io.BytesIO(sample_raw))
    if sample.columns != ["ID", "target"]:
        raise ValueError(f"sample_submission の列が想定と違います: {sample.columns}")
    train_x = train.select(columns).to_numpy()
    test_x = test.select(columns).to_numpy()
    y = train.get_column("target").to_numpy()
    check_features(train_x, "train")
    check_features(test_x, "test")
    if not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError("target に NaN/Inf または 0 以下の値があります")
    test_ids = test.get_column("ID").to_numpy()
    sample_ids = sample.get_column("ID").to_numpy()
    check_submission_ids(test_ids, sample_ids)
    return Dataset(
        train_x,
        y,
        test_x,
        train.get_column("ID").to_numpy(),
        test_ids,
        sample_ids,
        tuple(columns),
        data_hash,
    )


def write_submission(path: Path, ids: np.ndarray, target: np.ndarray) -> None:
    pl.DataFrame({"ID": ids, "target": target}).write_csv(path)


def read_submission(path: Path, ids: np.ndarray) -> np.ndarray:
    """提出 CSV を読み直し、列・ID の並び・有限性・非負を検査して target を返す。"""
    frame = pl.read_csv(path, schema_overrides={"ID": pl.String, "target": pl.Float64})
    if frame.columns != ["ID", "target"]:
        raise ValueError(f"提出の列が違います: {frame.columns}")
    if not np.array_equal(frame.get_column("ID").to_numpy(), ids):
        raise ValueError("提出の ID の並びが違います")
    target = frame.get_column("target").to_numpy()
    validate_regression(target, len(ids), lower=0.0)
    return target


def load_dataset(data_dir: Path = DATA_DIR) -> Dataset:
    raw = {name: read_verified(data_dir / name, sha) for name, sha in EXPECTED_SHA256.items()}
    joined = "\n".join(f"{name}:{EXPECTED_SHA256[name]}" for name in sorted(EXPECTED_SHA256))
    data_hash = hashlib.sha256(joined.encode("utf-8")).hexdigest()
    return parse_dataset(raw["train.csv"], raw["test.csv"], raw["sample_submission.csv"], data_hash)
