"""#028 Web Traffic のデータ読み込みと提出ファイル。

train_2.csv は wide 形式（1 行が 1 記事 `Page`、列が 2015-07-01〜2017-09-10 の日付）で、値は日別閲覧数
（NaN は未計測）。stage 2 の予測対象は全記事の 2017-09-13〜2017-11-13（62 日）。入力の末尾から
2 日（09-11・09-12）空く。key_2.csv が「`Page`_`日付`」→ 提出 `Id` の対応を与える。

学習・推論は (記事, 日付) の配列で扱い、提出時に sample_submission_2.csv の `Id` の並びへ戻す。
train_1.csv（〜2016-12-31）は stage 1 用の部分集合で、EDA で train_2 との一致を確かめるだけに使う。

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

# P0（2026-12-21）に Kaggle から取得した原本
EXPECTED_SHA256 = {
    "train_1.csv": "55b82dfbc3d93518390292003f6c656f6577d552c05e27fbf5bcb1a5b59781d6",
    "train_2.csv": "8858e532a7fd6e7b01846357ddead30d35f4b4229aff867a6389969e50493578",
    "key_2.csv": "55d09c96e6d06d6082951715de831882925b45e42b154af85e6ffd99919c335a",
    "sample_submission_2.csv": "742c2aa775fd08541e0ea8c79e1a1f61ff322c21428e4151864fd38ed7d3aaa0",
}

TRAIN_FIRST_DAY = pd.Timestamp("2015-07-01")
TRAIN_LAST_DAY = pd.Timestamp("2017-09-10")
TEST_FIRST_DAY = pd.Timestamp("2017-09-13")
TEST_LAST_DAY = pd.Timestamp("2017-11-13")
GAP_DAYS = 2  # 入力の末尾と予測窓の先頭の間の、値が与えられない日数
HORIZON_DAYS = 62
SUBMISSION_COLUMNS = ("Id", "Visits")


@dataclass(frozen=True)
class Series:
    """記事 × 日付の閲覧数。"""

    pages: np.ndarray  # (n,) object。`Page` の文字列
    days: pd.DatetimeIndex  # (d,) 連続した日付
    values: np.ndarray  # (n, d) float64。NaN は未計測

    def day_index(self, day: pd.Timestamp) -> int:
        """day の列番号。範囲外なら ValueError。"""
        k = int((day - self.days[0]).days)
        if not 0 <= k < len(self.days) or self.days[k] != day:
            raise ValueError(
                f"{day.date()} は {self.days[0].date()}〜{self.days[-1].date()} の外です"
            )
        return k


@dataclass(frozen=True)
class SubmissionKey:
    """提出の Id を (記事, 予測日) の配列に並べたもの。"""

    ids: np.ndarray  # (n, HORIZON_DAYS) object。行は Series.pages と同じ記事順
    days: pd.DatetimeIndex  # (HORIZON_DAYS,)
    sample_ids: np.ndarray  # (n * HORIZON_DAYS,) object。sample_submission_2 の Id の並び
    order: np.ndarray  # (n * HORIZON_DAYS,) int64。sample の i 行目は ids.reshape(-1)[order[i]]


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


def parse_series(raw: bytes, first_day: pd.Timestamp, last_day: pd.Timestamp) -> Series:
    """wide 形式の CSV を Series にする。

    列が `Page` と first_day〜last_day の連続した日付であること、`Page` が一意で欠けないこと、
    値が NaN か非負の整数であることを確かめる。満たさない表は ValueError にする。
    """
    frame = pl.read_csv(io.BytesIO(raw), infer_schema=False)
    days = pd.date_range(first_day, last_day, freq="D")
    expected = ["Page", *(d.strftime("%Y-%m-%d") for d in days)]
    if frame.columns != expected:
        raise ValueError(f"列構成が想定と違います（{frame.width} 列、先頭 {frame.columns[:3]}）")
    pages_col = frame.get_column("Page")
    if pages_col.null_count() > 0:
        raise ValueError("Page に欠損があります")
    pages = pages_col.to_numpy().astype(object)
    if len(set(pages)) != len(pages):
        raise ValueError("Page が一意ではありません")
    values = (
        frame.drop("Page")
        .select(pl.all().cast(pl.Float64, strict=True))
        .to_numpy()
        .astype(np.float64)
    )
    observed = values[~np.isnan(values)]
    if not np.isfinite(observed).all() or (observed < 0).any():
        raise ValueError("Inf または負の閲覧数があります")
    if (observed != np.floor(observed)).any():
        raise ValueError("整数でない閲覧数があります")
    return Series(pages=pages, days=days, values=values)


def parse_key(raw: bytes, pages: np.ndarray) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """key_2.csv を (記事, 予測日) の Id 配列にする。

    全記事 × 全予測日がちょうど 1 回ずつ現れ、Id が一意であることを確かめる。
    """
    frame = pl.read_csv(io.BytesIO(raw), infer_schema=False)
    if frame.columns != ["Page", "Id"]:
        raise ValueError(f"key の列構成が想定と違います: {frame.columns}")
    days = pd.date_range(TEST_FIRST_DAY, TEST_LAST_DAY, freq="D")
    day_pos = {d.strftime("%Y-%m-%d"): k for k, d in enumerate(days)}
    page_pos = {p: i for i, p in enumerate(pages)}
    n, h = len(pages), len(days)
    if frame.height != n * h:
        raise ValueError(f"key の行数 {frame.height} が {n} 記事 × {h} 日と違います")
    page_date = frame.get_column("Page")
    bad = page_date.filter(page_date.str.slice(-11, 1).fill_null("") != "_")
    if len(bad) > 0:
        raise ValueError(f"Page_date の形式が不正です: {bad[0]!r}")
    row = page_date.str.head(-11).replace_strict(page_pos, default=-1, return_dtype=pl.Int64)
    col = page_date.str.tail(10).replace_strict(day_pos, default=-1, return_dtype=pl.Int64)
    i, k = row.to_numpy(), col.to_numpy()
    if (i < 0).any() or (k < 0).any():
        first = page_date[int(np.flatnonzero((i < 0) | (k < 0))[0])]
        raise ValueError(f"key に train_2 に無い記事か予測期間外の日付があります: {first!r}")
    if len(np.unique(i * h + k)) != n * h:
        raise ValueError("key で同じ記事・日付が重複しています")
    ids = np.empty((n, h), dtype=object)
    ids[i, k] = frame.get_column("Id").to_numpy()
    if len(set(ids.reshape(-1))) != n * h:
        raise ValueError("key の Id が一意ではありません")
    return ids, days


def parse_sample_ids(raw: bytes, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """sample_submission_2 の Id の並びと、key の配列からその並びへの添字。

    Id の集合が key と一致することを確かめる。
    """
    body = csv_body(list(csv.reader(io.StringIO(raw.decode("utf-8")))), "sample_submission_2")
    sample_ids = np.array([r[0] for r in body], dtype=object)
    flat = ids.reshape(-1)
    pos = {id_: j for j, id_ in enumerate(flat)}
    if len(sample_ids) != len(flat):
        raise ValueError(f"sample の行数 {len(sample_ids)} が key の {len(flat)} と違います")
    order = np.empty(len(sample_ids), dtype=np.int64)
    for j, id_ in enumerate(sample_ids):
        k = pos.get(id_)
        if k is None:
            raise ValueError(f"sample の Id {id_!r} が key にありません")
        order[j] = k
    if len(np.unique(order)) != len(order):
        raise ValueError("sample の Id が重複しています")
    return sample_ids, order


def csv_body(rows: list[list[str]], label: str) -> list[list[str]]:
    """ヘッダーが SUBMISSION_COLUMNS で、全データ行がちょうど 2 列であることを確かめて本体を返す。"""
    if not rows or tuple(rows[0]) != SUBMISSION_COLUMNS:
        raise ValueError(f"{label} のヘッダーが {rows[0] if rows else '（空）'} です")
    body = rows[1:]
    bad = [i for i, r in enumerate(body) if len(r) != len(SUBMISSION_COLUMNS)]
    if bad:
        raise ValueError(f"{label} の {len(bad)} 行の列数が不正です（最初はデータ行 {bad[0] + 1}）")
    return body


def load_train() -> Series:
    raw = read_verified(DATA_DIR / "train_2.csv", EXPECTED_SHA256["train_2.csv"])
    return parse_series(raw, TRAIN_FIRST_DAY, TRAIN_LAST_DAY)


def load_train_1() -> Series:
    raw = read_verified(DATA_DIR / "train_1.csv", EXPECTED_SHA256["train_1.csv"])
    return parse_series(raw, TRAIN_FIRST_DAY, pd.Timestamp("2016-12-31"))


def load_test_key(pages: np.ndarray) -> SubmissionKey:
    ids, days = parse_key(
        read_verified(DATA_DIR / "key_2.csv", EXPECTED_SHA256["key_2.csv"]), pages
    )
    sample_ids, order = parse_sample_ids(
        read_verified(
            DATA_DIR / "sample_submission_2.csv", EXPECTED_SHA256["sample_submission_2.csv"]
        ),
        ids,
    )
    return SubmissionKey(ids=ids, days=days, sample_ids=sample_ids, order=order)


def data_hash(
    names: tuple[str, ...] = ("train_2.csv", "key_2.csv", "sample_submission_2.csv"),
) -> str:
    return combined_hash({n: EXPECTED_SHA256[n] for n in names})


def validate_predictions(pred: np.ndarray, n_pages: int, horizon: int = HORIZON_DAYS) -> None:
    """保存・提出してよい予測かを確かめる（形状・有限性・非負）。"""
    if pred.shape != (n_pages, horizon):
        raise ValueError(f"予測の形状 {pred.shape} が ({n_pages}, {horizon}) と違います")
    if not np.isfinite(pred).all():
        raise ValueError("予測に NaN/Inf があります")
    if (pred < 0).any():
        raise ValueError("予測に負の値があります")


def write_submission(path: Path, key: SubmissionKey, pred: np.ndarray) -> None:
    """(記事, 予測日) の予測を sample_submission_2 の行順に並べて書く。"""
    validate_predictions(pred, key.ids.shape[0], key.ids.shape[1])
    flat_ids = key.ids.reshape(-1)[key.order]
    if not np.array_equal(flat_ids, key.sample_ids):
        raise ValueError("key の並べ替えが sample_submission_2 の Id と一致しません")
    flat_pred = pred.reshape(-1)[key.order]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(SUBMISSION_COLUMNS)
        writer.writerows((i, repr(float(p))) for i, p in zip(flat_ids, flat_pred, strict=True))


def read_submission(path: Path, key: SubmissionKey) -> np.ndarray:
    """提出 CSV を読み、ヘッダー・列数・行数・Id の並び・有限性・非負を確かめて
    (記事, 予測日) の予測を返す。"""
    with path.open(encoding="utf-8", newline="") as f:
        body = csv_body(list(csv.reader(f)), "提出")
    if len(body) != len(key.sample_ids):
        raise ValueError(f"提出の行数 {len(body)} が {len(key.sample_ids)} と違います")
    ids = np.array([r[0] for r in body], dtype=object)
    if not np.array_equal(ids, key.sample_ids):
        raise ValueError("提出の Id が sample_submission_2 の Id・並びと一致しません")
    flat = np.empty(len(body), dtype=np.float64)
    flat[key.order] = np.array([float(r[1]) for r in body], dtype=np.float64)
    pred = flat.reshape(key.ids.shape)
    validate_predictions(pred, key.ids.shape[0], key.ids.shape[1])
    return pred
