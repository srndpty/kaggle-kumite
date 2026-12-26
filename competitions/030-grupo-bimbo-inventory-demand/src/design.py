"""週単位の予測契約。行 ID は train.csv の 0 始まりの位置。"""

from pathlib import Path

import numpy as np
import polars as pl

from kumite.contracts import canonical_sha256
from kumite.crossfit import Split, split_roles
from kumite.provenance import array_sha256

ROOT = Path(__file__).resolve().parents[1]
WEEK = "Semana"
PAIR = ["Cliente_ID", "Producto_ID"]
KEYS = ["Agencia_ID", "Canal_ID", "Ruta_SAK", *PAIR]
TARGET = "Demanda_uni_equil"
ORIGINS = (5, 7)
TEST_ORIGIN = 9


def identity(rows: pl.DataFrame) -> dict[str, str]:
    """列ごとの原順ハッシュを列名付きで束ねる。"""
    hashes = {name: array_sha256(rows[name].to_numpy()) for name in (WEEK, *KEYS)}
    return {"week_sha256": hashes[WEEK], "key_sha256": canonical_sha256(hashes)}


def verify_identity(rows: pl.DataFrame, expected: dict[str, str]) -> None:
    if identity(rows) != expected:
        raise ValueError("原順の週または行キーが変化")


def make_splits(weeks: np.ndarray) -> list[Split]:
    if weeks.ndim != 1 or set(np.unique(weeks)) != set(range(3, 10)):
        raise ValueError("学習週が不正")
    return [
        (np.flatnonzero(weeks <= origin), np.flatnonzero((weeks > origin) & (weeks <= origin + 2)))
        for origin in ORIGINS
    ]


def split_hash(weeks: np.ndarray) -> str:
    roles = split_roles(len(weeks), make_splits(weeks))
    if not np.array_equal((roles == 2).sum(axis=0, dtype=np.uint8), weeks >= 6):
        raise ValueError("検証範囲に重複または欠落")
    return array_sha256(roles)


def read_rows(test: bool = False) -> pl.DataFrame:
    columns = [WEEK, *KEYS, "id" if test else TARGET]
    data = (
        pl.scan_csv(
            ROOT / "data" / ("test.csv" if test else "train.csv"),
            schema_overrides=dict.fromkeys(columns, pl.UInt32),
        )
        .select(columns)
        .collect(engine="streaming")
    )
    if any(data.null_count().row(0)):
        raise ValueError("必須列の欠損")
    return data


SEGMENTS = ("known", "new_pair_known_product", "new_product")


def segments(rows: pl.DataFrame, origin: int) -> np.ndarray:
    """履歴のキーだけで 0=既知、1=初出ペア・既知商品、2=初出商品。"""
    history = rows.filter(pl.col(WEEK) <= origin)
    query = rows.filter(pl.col(WEEK).is_between(origin + 1, origin + 2))

    def packed(frame: pl.DataFrame) -> np.ndarray:
        return (frame[PAIR[0]].to_numpy().astype(np.uint64) << 32) | frame[
            PAIR[1]
        ].to_numpy().astype(np.uint64)

    past = np.sort(packed(history))
    keys = packed(query)
    known = past[np.searchsorted(past, keys).clip(max=len(past) - 1)] == keys
    product = np.isin(query[PAIR[1]].to_numpy(), history[PAIR[1]].to_numpy())
    return np.where(known, 0, np.where(product, 1, 2)).astype(np.uint8)
