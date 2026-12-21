"""#029 Ventilator Pressure のデータ読み込みと提出ファイル。

train.csv / test.csv は 1 行が 1 時刻。`breath_id` ごとに 80 時刻が続く（読み込み時に確かめる）。
学習・推論は breath 単位の配列 (n_breath, 80) で扱い、提出時に行の並びへ戻す。
提出の `id` は sample_submission.csv を正本とし、test.csv の `id` 列と同じ並びであることを確かめる。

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
import polars as pl

COMPETITION_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = COMPETITION_DIR / "data"
TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"
SAMPLE_SUBMISSION_PATH = DATA_DIR / "sample_submission.csv"

# P0（2026-12-21）に Kaggle から取得した原本
EXPECTED_SHA256 = {
    "train.csv": "2528a51fc9ad2a98829a3268867436d47e24f498fe478c698ece862fd5b1a492",
    "test.csv": "8ec18e4763a6b093d3e13709f83b433667a8870397be2bc522bc009da09e92d2",
    "sample_submission.csv": "11c3a25ff7f183b0a0d7ce22d4f994a5022419a15e49a72aed905ad9643914dd",
}

STEPS = 80
INPUT_COLUMNS = ("id", "breath_id", "R", "C", "time_step", "u_in", "u_out")
TARGET = "pressure"
SUBMISSION_COLUMNS = ("id", "pressure")


@dataclass(frozen=True)
class Breaths:
    """breath 単位に並べた系列。各配列の先頭次元は breath、2 次元目は時刻（STEPS）。"""

    breath_id: np.ndarray  # (n,) int64
    ids: np.ndarray  # (n, STEPS) int64。元の行の id
    r: np.ndarray  # (n,) int64。breath 内で一定
    c: np.ndarray  # (n,) int64。breath 内で一定
    time_step: np.ndarray  # (n, STEPS) float64
    u_in: np.ndarray  # (n, STEPS) float64
    u_out: np.ndarray  # (n, STEPS) int64。0 の時刻だけが採点対象


@dataclass(frozen=True)
class Dataset:
    train: Breaths
    pressure: np.ndarray  # (n_train, STEPS) float64
    test: Breaths
    sample_ids: np.ndarray  # (n_test * STEPS,) int64。sample_submission.csv の id 列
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


def to_breaths(frame: pl.DataFrame) -> Breaths:
    """行の表を breath 単位の配列にする。

    行が breath_id ごとに連続し、各 breath がちょうど STEPS 行で time_step が狭義単調増加、
    R・C が breath 内で一定であることを確かめる。満たさない表は ValueError にする。
    """
    if tuple(frame.columns[: len(INPUT_COLUMNS)]) != INPUT_COLUMNS:
        raise ValueError(f"列構成が想定と違います: {frame.columns}")
    if frame.height % STEPS != 0:
        raise ValueError(f"行数 {frame.height} が {STEPS} の倍数ではありません")
    n = frame.height // STEPS
    if frame.select(pl.all().is_null().any()).row(0) != (False,) * frame.width:
        raise ValueError("欠損値があります")

    def grid(name: str, dtype: type) -> np.ndarray:
        return frame.get_column(name).to_numpy().astype(dtype).reshape(n, STEPS)

    breath = grid("breath_id", np.int64)
    if not (breath == breath[:, :1]).all():
        raise ValueError("breath_id が 80 行ずつ連続していません")
    breath_id = breath[:, 0]
    if len(np.unique(breath_id)) != n:
        raise ValueError("同じ breath_id が離れた位置に再び現れます")
    r = grid("R", np.int64)
    c = grid("C", np.int64)
    if not ((r == r[:, :1]).all() and (c == c[:, :1]).all()):
        raise ValueError("R・C が breath 内で一定ではありません")
    time_step = grid("time_step", np.float64)
    if not (np.diff(time_step, axis=1) > 0).all():
        raise ValueError("time_step が breath 内で狭義単調増加ではありません")
    u_in = grid("u_in", np.float64)
    u_out = grid("u_out", np.int64)
    if not np.isin(u_out, (0, 1)).all():
        raise ValueError("u_out が 0/1 以外の値を含みます")
    if not (np.isfinite(time_step).all() and np.isfinite(u_in).all()):
        raise ValueError("NaN/Inf があります")
    return Breaths(
        breath_id=breath_id,
        ids=grid("id", np.int64),
        r=r[:, 0],
        c=c[:, 0],
        time_step=time_step,
        u_in=u_in,
        u_out=u_out,
    )


def parse_train(raw: bytes) -> tuple[Breaths, np.ndarray]:
    frame = pl.read_csv(io.BytesIO(raw))
    if tuple(frame.columns) != (*INPUT_COLUMNS, TARGET):
        raise ValueError(f"train の列構成が想定と違います: {frame.columns}")
    breaths = to_breaths(frame)
    pressure = frame.get_column(TARGET).to_numpy().astype(np.float64).reshape(-1, STEPS)
    if not np.isfinite(pressure).all():
        raise ValueError("train の pressure に NaN/Inf があります")
    return breaths, pressure


def parse_test(raw: bytes) -> Breaths:
    frame = pl.read_csv(io.BytesIO(raw))
    if tuple(frame.columns) != INPUT_COLUMNS:
        raise ValueError(f"test の列構成が想定と違います: {frame.columns}")
    return to_breaths(frame)


def csv_body(rows: list[list[str]], label: str) -> list[list[str]]:
    """ヘッダーが SUBMISSION_COLUMNS で、全データ行がちょうど 2 列であることを確かめて本体を返す。"""
    if not rows or tuple(rows[0]) != SUBMISSION_COLUMNS:
        raise ValueError(f"{label} のヘッダーが {rows[0] if rows else '（空）'} です")
    body = rows[1:]
    bad = [i for i, r in enumerate(body) if len(r) != len(SUBMISSION_COLUMNS)]
    if bad:
        raise ValueError(f"{label} の {len(bad)} 行の列数が不正です（最初はデータ行 {bad[0] + 1}）")
    return body


def parse_sample_ids(raw: bytes, test: Breaths) -> np.ndarray:
    """sample_submission.csv の id 列。test.csv の行順の id と一致することを確かめる。"""
    body = csv_body(list(csv.reader(io.StringIO(raw.decode("utf-8")))), "sample_submission")
    ids = np.array([int(r[0]) for r in body], dtype=np.int64)
    if not np.array_equal(ids, test.ids.reshape(-1)):
        raise ValueError("sample_submission の id が test.csv の行順の id と一致しません")
    return ids


def load_dataset() -> Dataset:
    hashes = dict(EXPECTED_SHA256)
    train, pressure = parse_train(read_verified(TRAIN_PATH, hashes["train.csv"]))
    test = parse_test(read_verified(TEST_PATH, hashes["test.csv"]))
    sample_ids = parse_sample_ids(
        read_verified(SAMPLE_SUBMISSION_PATH, hashes["sample_submission.csv"]), test
    )
    return Dataset(
        train=train,
        pressure=pressure,
        test=test,
        sample_ids=sample_ids,
        file_hashes=hashes,
        data_hash=combined_hash(hashes),
    )


def validate_predictions(pred: np.ndarray, n_breaths: int) -> None:
    """保存・提出してよい予測かを確かめる（breath 単位の形状と有限性）。"""
    if pred.shape != (n_breaths, STEPS):
        raise ValueError(f"予測の形状 {pred.shape} が ({n_breaths}, {STEPS}) と違います")
    if not np.isfinite(pred).all():
        raise ValueError("予測に NaN/Inf があります")


def write_submission(path: Path, test: Breaths, sample_ids: np.ndarray, pred: np.ndarray) -> None:
    """breath 単位の予測を sample_submission の行順に並べて書く。"""
    validate_predictions(pred, len(test.breath_id))
    ids = test.ids.reshape(-1)
    if not np.array_equal(ids, sample_ids):
        raise ValueError("test の id の並びが sample_submission と一致しません")
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(SUBMISSION_COLUMNS)
        writer.writerows(
            (int(i), repr(float(p))) for i, p in zip(ids, pred.reshape(-1), strict=True)
        )


def read_submission(path: Path, test: Breaths, sample_ids: np.ndarray) -> np.ndarray:
    """提出 CSV を読み、ヘッダー・各行の列数・行数・id の一意性と並び・有限性を確かめて
    breath 単位の予測を返す。"""
    with path.open(encoding="utf-8", newline="") as f:
        body = csv_body(list(csv.reader(f)), "提出")
    if len(body) != len(sample_ids):
        raise ValueError(f"提出の行数 {len(body)} が {len(sample_ids)} と違います")
    ids = np.array([int(r[0]) for r in body], dtype=np.int64)
    if len(np.unique(ids)) != len(ids):
        raise ValueError("提出の id が一意ではありません")
    if not np.array_equal(ids, sample_ids):
        raise ValueError("提出の id が sample_submission の id・並びと一致しません")
    pred = np.array([float(r[1]) for r in body], dtype=np.float64).reshape(-1, STEPS)
    validate_predictions(pred, len(test.breath_id))
    return pred
