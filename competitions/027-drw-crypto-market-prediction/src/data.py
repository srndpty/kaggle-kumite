"""#027 DRW Crypto のデータ読み込みと提出ファイル。

train.parquet は 2023-03-01〜2024-02-29 の分足（525,886 行）。時刻はインデックス列 `__index_level_0__`。
test.parquet（538,150 行）には時刻がなく、行は並べ替えられている。`label` 列はすべて 0 の仮の値。
提出の `ID` は sample_submission.csv を正本とし、test の行順と 1 対 1 に対応させる。

原本は P0 で取得したファイルの SHA-256 に固定する。読み込むたびに、ハッシュを取ったバイト列そのものを
解析する（ハッシュの確認後にファイルが差し替わっても、別の内容を読まない）。
"""

from __future__ import annotations

import csv
import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

COMPETITION_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = COMPETITION_DIR / "data"
TRAIN_PATH = DATA_DIR / "train.parquet"
TEST_PATH = DATA_DIR / "test.parquet"
SAMPLE_SUBMISSION_PATH = DATA_DIR / "sample_submission.csv"

# P0（2026-12-21）に Kaggle から取得した原本
EXPECTED_SHA256 = {
    "train.parquet": "9ed0792a0d3e5d7deb92d1b56ada53a873b2b17eb0642051afc52b264ec85fb1",
    "test.parquet": "8559d07267aa78b05c4e0928727f127985250bdab665ceb34cbdee1987871eb1",
    "sample_submission.csv": "8d679343358ec4bf8f28d74b6296d3503cabb3f4a4b0c2dd7c922577ad9e66a9",
}

TIME_COLUMN = "__index_level_0__"
TARGET = "label"
MARKET_FEATURES = ("bid_qty", "ask_qty", "buy_qty", "sell_qty", "volume")
N_ANONYMOUS = 780
FEATURES = MARKET_FEATURES + tuple(f"X{i}" for i in range(1, N_ANONYMOUS + 1))
N_TRAIN = 525_886
N_TEST = 538_150
SUBMISSION_COLUMNS = ("ID", "prediction")


@dataclass(frozen=True)
class Dataset:
    x: np.ndarray  # (N_TRAIN, len(FEATURES)) float32
    y: np.ndarray  # (N_TRAIN,) float64
    time: pd.Series  # 分単位の時刻（昇順）
    x_test: np.ndarray  # (N_TEST, len(FEATURES)) float32。並びは test.parquet の行順
    test_ids: np.ndarray  # (N_TEST,) int64。sample_submission.csv の ID 列
    file_hashes: dict[str, str]
    data_hash: str  # file_hashes を名前順に連結した SHA-256


def read_verified(path: Path, expected_sha256: str) -> bytes:
    """ファイルを読み、期待する SHA-256 と一致したバイト列を返す。"""
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != expected_sha256:
        raise ValueError(f"{path.name} の SHA-256 {actual} が期待値 {expected_sha256} と違います")
    return raw


def combined_hash(file_hashes: dict[str, str]) -> str:
    text = "\n".join(f"{name}:{file_hashes[name]}" for name in sorted(file_hashes))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def check_columns(columns: list[str], *, train: bool) -> None:
    """列構成が想定どおりかを確かめる。特徴量の並びを列名で固定する。"""
    expected = [*FEATURES, TARGET, TIME_COLUMN] if train else [*FEATURES, TARGET]
    if columns != expected:
        missing = sorted(set(expected) - set(columns))
        extra = sorted(set(columns) - set(expected))
        raise ValueError(
            f"列構成が想定と違います（不足 {missing[:5]}、余分 {extra[:5]}、順序も確認）"
        )


def parse_train(raw: bytes) -> tuple[np.ndarray, np.ndarray, pd.Series]:
    frame = pl.read_parquet(io.BytesIO(raw))
    check_columns(frame.columns, train=True)
    if frame.height != N_TRAIN:
        raise ValueError(f"train の行数 {frame.height} が想定 {N_TRAIN} と違います")
    time = pd.Series(frame.get_column(TIME_COLUMN).to_numpy(), name="time")
    if not time.is_monotonic_increasing or not time.is_unique:
        raise ValueError("train の時刻が昇順・一意ではありません")
    x = frame.select(FEATURES).to_numpy().astype(np.float32)
    y = frame.get_column(TARGET).to_numpy().astype(np.float64)
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("train に NaN/Inf があります")
    return x, y, time


def parse_test(raw: bytes) -> np.ndarray:
    frame = pl.read_parquet(io.BytesIO(raw))
    check_columns(frame.columns, train=False)
    if frame.height != N_TEST:
        raise ValueError(f"test の行数 {frame.height} が想定 {N_TEST} と違います")
    if (frame.get_column(TARGET) != 0).any():
        raise ValueError("test の label 列が仮の値（すべて 0）ではありません")
    x = frame.select(FEATURES).to_numpy().astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError("test に NaN/Inf があります")
    return x


def parse_sample_ids(raw: bytes) -> np.ndarray:
    """sample_submission.csv の ID 列。test の行順に 1..N_TEST が並ぶことを確かめる。"""
    rows = list(csv.reader(io.StringIO(raw.decode("utf-8"))))
    if tuple(rows[0]) != SUBMISSION_COLUMNS:
        raise ValueError(f"sample_submission の列が {rows[0]} です")
    ids = np.array([int(r[0]) for r in rows[1:]], dtype=np.int64)
    if len(ids) != N_TEST or not np.array_equal(ids, np.arange(1, N_TEST + 1)):
        raise ValueError("sample_submission の ID が test の行順の 1..N と一致しません")
    return ids


def load_dataset() -> Dataset:
    hashes = dict(EXPECTED_SHA256)
    x, y, time = parse_train(read_verified(TRAIN_PATH, hashes["train.parquet"]))
    x_test = parse_test(read_verified(TEST_PATH, hashes["test.parquet"]))
    ids = parse_sample_ids(read_verified(SAMPLE_SUBMISSION_PATH, hashes["sample_submission.csv"]))
    return Dataset(
        x=x,
        y=y,
        time=time,
        x_test=x_test,
        test_ids=ids,
        file_hashes=hashes,
        data_hash=combined_hash(hashes),
    )


def validate_predictions(pred: np.ndarray, n_rows: int) -> None:
    """提出・保存してよい予測かを確かめる（形状、有限、非定数）。"""
    if pred.shape != (n_rows,):
        raise ValueError(f"予測の形状 {pred.shape} が ({n_rows},) と違います")
    if not np.isfinite(pred).all():
        raise ValueError("予測に NaN/Inf があります")
    if float(np.std(pred)) == 0.0:
        raise ValueError("予測が定数で、Pearson 相関が定義できません")


def write_submission(path: Path, ids: np.ndarray, pred: np.ndarray) -> None:
    validate_predictions(pred, len(ids))
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(SUBMISSION_COLUMNS)
        writer.writerows((int(i), repr(float(p))) for i, p in zip(ids, pred, strict=True))


def read_submission(path: Path, expected_ids: np.ndarray) -> np.ndarray:
    """提出 CSV を読み、列・行数・ID の一意性と並び・予測の有限性と非定数を確かめて予測を返す。"""
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    if tuple(rows[0]) != SUBMISSION_COLUMNS:
        raise ValueError(f"提出の列が {rows[0]} です")
    body = rows[1:]
    if len(body) != len(expected_ids):
        raise ValueError(f"提出の行数 {len(body)} が {len(expected_ids)} と違います")
    ids = np.array([int(r[0]) for r in body], dtype=np.int64)
    if len(np.unique(ids)) != len(ids):
        raise ValueError("提出の ID が一意ではありません")
    if not np.array_equal(ids, expected_ids):
        raise ValueError("提出の ID が sample_submission の ID・並びと一致しません")
    pred = np.array([float(r[1]) for r in body], dtype=np.float64)
    validate_predictions(pred, len(expected_ids))
    return pred
