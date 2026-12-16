"""#095 Open Problems - Multimodal Single-Cell Integration の入力監査と HDF5 読込。"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import h5py
import hdf5plugin
import numpy as np
import pandas as pd
from scipy import sparse

from kumite.provenance import file_sha256

_HDF5_FILTERS = hdf5plugin.FILTERS  # HDF5 圧縮フィルタの登録を維持する

if TYPE_CHECKING:
    from collections.abc import Iterator

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DATA_VERSION = "kaggle-open-problems-multimodal-v1"

REQUIRED_FILES = (
    "metadata.csv",
    "evaluation_ids.csv",
    "train_cite_inputs.h5",
    "train_cite_targets.h5",
    "test_cite_inputs.h5",
    "train_multi_inputs.h5",
    "train_multi_targets.h5",
    "test_multi_inputs.h5",
)

N_CITE_TRAIN = 70_988
N_CITE_TEST = 48_663
N_CITE_FEATURES = 22_050
N_CITE_TARGETS = 140

N_MULTI_TRAIN = 105_942
N_MULTI_TEST = 55_935
N_MULTI_EVAL_CELLS = 16_780
N_MULTI_FEATURES = 228_942
N_MULTI_TARGETS = 23_418
N_EVAL_ROWS = 65_744_180
N_CITE_EVAL_ROWS = N_CITE_TEST * N_CITE_TARGETS
N_MULTI_EVAL_ROWS = N_EVAL_ROWS - N_CITE_EVAL_ROWS

# evaluation_ids.csv に含まれる評価細胞数の比率（48,663 : 16,780）
W_CITE = N_CITE_TEST / (N_CITE_TEST + N_MULTI_EVAL_CELLS)
W_MULTI = N_MULTI_EVAL_CELLS / (N_CITE_TEST + N_MULTI_EVAL_CELLS)


@dataclass(frozen=True)
class DataManifest:
    """生データ 8 ファイルの SHA-256 マニフェストとメタデータ。"""

    data_dir: Path
    file_hashes: dict[str, str]
    data_hash: str


def sparse_shape(mat: sparse.csr_matrix) -> tuple[int, int]:
    """scipy.sparse 行列の 2 次元形状を型安全に返す。"""
    shape = mat.shape
    if shape is None or len(shape) != 2:
        raise ValueError(f"2 次元スパース行列が必要です: shape={shape}")
    return int(shape[0]), int(shape[1])


def fingerprint(mapping: dict[str, str]) -> str:
    payload = json.dumps(mapping, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def audit_input(data_dir: Path = DATA) -> DataManifest:
    """必須 8 ファイルの存在と SHA-256 を検証してマニフェストを返す。"""
    hashes: dict[str, str] = {}
    for name in REQUIRED_FILES:
        path = data_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"必須データファイルがありません: {path}")
        hashes[name] = file_sha256(path)
    return DataManifest(data_dir=data_dir, file_hashes=hashes, data_hash=fingerprint(hashes))


def read_h5_axes(path: Path) -> tuple[list[str], list[str], tuple[int, int]]:
    """pandas HDF5 (fixed format) の行 ID・列 ID・行列形状を返し、ID の一意性を検証する。"""
    with h5py.File(path, "r") as handle:
        group = next(iter(handle.values()))
        cols = [x.decode("utf-8") for x in group["axis0"][:]]
        rows = [x.decode("utf-8") for x in group["axis1"][:]]
        shape = tuple(int(v) for v in group["block0_values"].shape)
    if shape != (len(rows), len(cols)):
        raise ValueError(f"HDF5 形状不一致: {path} {shape} != ({len(rows)}, {len(cols)})")
    if len(set(rows)) != len(rows):
        raise ValueError(f"HDF5 の行 ID に重複があります: {path}")
    if len(set(cols)) != len(cols):
        raise ValueError(f"HDF5 の列 ID に重複があります: {path}")
    return rows, cols, (shape[0], shape[1])


def iter_h5_chunks(path: Path, chunk_rows: int = 4096) -> Iterator[tuple[int, int, np.ndarray]]:
    """pandas HDF5 の block0_values を行チャンクで順次読み出す。"""
    with h5py.File(path, "r") as handle:
        group = next(iter(handle.values()))
        ds = group["block0_values"]
        n_rows = int(ds.shape[0])
        for start in range(0, n_rows, chunk_rows):
            end = min(start + chunk_rows, n_rows)
            yield start, end, np.asarray(ds[start:end, :], dtype=np.float32)


def load_metadata(data_dir: Path = DATA) -> pd.DataFrame:
    """metadata.csv を読み込み、必須列・一意性を検査して cell_id index で返す。"""
    df = pd.read_csv(data_dir / "metadata.csv")
    expected = ["cell_id", "day", "donor", "cell_type", "technology"]
    if list(df.columns) != expected:
        raise ValueError(f"metadata.csv の列が不正です: {list(df.columns)}")
    if df["cell_id"].duplicated().any():
        raise ValueError("metadata.csv に重複した cell_id があります")
    return df.set_index("cell_id")


def donor_day_arrays(
    meta: pd.DataFrame, cell_ids: list[str], technology: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """cell_id 順に対応する donor・day・cell_type 配列を返す。"""
    sub = meta.reindex(cell_ids)
    if sub["donor"].isna().any():
        raise ValueError(f"{technology} の cell_id が metadata.csv に欠落しています")
    if not (sub["technology"] == technology).all():
        raise ValueError(f"technology 不一致が混入しています: expected={technology}")
    donors = sub["donor"].to_numpy(dtype=np.int64)
    days = sub["day"].to_numpy(dtype=np.int64)
    cell_types = sub["cell_type"].to_numpy(dtype=str)
    return donors, days, cell_types
