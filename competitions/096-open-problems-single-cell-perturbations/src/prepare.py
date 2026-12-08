"""#096 Open Problems – Single-Cell Perturbations のデータ読み込みと検証。"""

from __future__ import annotations

import csv
import hashlib
import io
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

META_COLUMNS = ("cell_type", "sm_name", "sm_lincs_id", "SMILES", "control")
ID_MAP_COLUMNS = ("id", "cell_type", "sm_name")
REQUIRED_FILES = ("de_train.parquet", "id_map.csv", "sample_submission.csv")


@dataclass(frozen=True)
class Dataset:
    """照合済みバイト列から読み込んだ学習・テストデータ。"""

    cell_type: tuple[str, ...]
    sm_name: tuple[str, ...]
    smiles: tuple[str, ...]
    control: np.ndarray
    y: np.ndarray
    gene_names: tuple[str, ...]
    test_id: np.ndarray
    test_cell_type: tuple[str, ...]
    test_sm_name: tuple[str, ...]
    test_smiles: tuple[str, ...]
    data_hash: str
    file_hashes: dict[str, str]

    @property
    def n_train(self) -> int:
        return len(self.cell_type)

    @property
    def n_test(self) -> int:
        return len(self.test_cell_type)

    @property
    def n_genes(self) -> int:
        return len(self.gene_names)

    @property
    def submission_columns(self) -> tuple[str, ...]:
        return ("id", *self.gene_names)


def _manifest_hash(file_hashes: dict[str, str]) -> str:
    payload = json.dumps(file_hashes, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _parse_id_map(raw: bytes) -> tuple[np.ndarray, tuple[str, ...], tuple[str, ...]]:
    text = raw.decode("utf-8")
    rows = list(csv.reader(io.StringIO(text)))
    if not rows:
        raise ValueError("id_map.csv が空です")
    header = tuple(rows[0])
    if header != ID_MAP_COLUMNS:
        raise ValueError(f"id_map.csv の列が不正です: {header}")
    if len(rows) < 2:
        raise ValueError("id_map.csv にデータ行がありません")
    ids: list[int] = []
    cts: list[str] = []
    sms: list[str] = []
    for i, row in enumerate(rows[1:], start=1):
        if len(row) != 3:
            raise ValueError(f"id_map.csv 行 {i} の列数が 3 ではありません: {len(row)}")
        ids.append(int(row[0]))
        cts.append(row[1])
        sms.append(row[2])
    id_arr = np.asarray(ids, dtype=np.int64)
    if len(set(ids)) != len(ids):
        raise ValueError("id_map.csv に重複した id があります")
    return id_arr, tuple(cts), tuple(sms)


def _parse_sample_submission_header_and_ids(raw: bytes) -> tuple[tuple[str, ...], np.ndarray]:
    text = raw.decode("utf-8")
    reader = csv.reader(io.StringIO(text))
    header = next(reader, None)
    if header is None or len(header) < 2 or header[0] != "id":
        raise ValueError("sample_submission.csv のヘッダが不正です")
    ids: list[int] = []
    expected_width = len(header)
    for row_idx, row in enumerate(reader, start=1):
        if len(row) != expected_width:
            raise ValueError(
                f"sample_submission.csv 行 {row_idx} の列数が一致しません: {len(row)} != {expected_width}"
            )
        ids.append(int(row[0]))
    if not ids:
        raise ValueError("sample_submission.csv にデータ行がありません")
    return tuple(header[1:]), np.asarray(ids, dtype=np.int64)


def load_dataset(data_dir: Path) -> Dataset:
    """公式 3 ファイルを照合済みバイト列から読み込み、構造不変条件を検証して返す。"""
    raw_bytes: dict[str, bytes] = {}
    file_hashes: dict[str, str] = {}
    for name in REQUIRED_FILES:
        path = data_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"必須データファイルがありません: {path}")
        content = path.read_bytes()
        raw_bytes[name] = content
        file_hashes[name] = hashlib.sha256(content).hexdigest()

    de = pl.read_parquet(io.BytesIO(raw_bytes["de_train.parquet"]))
    cols = tuple(de.columns)
    if len(cols) <= len(META_COLUMNS) or cols[: len(META_COLUMNS)] != META_COLUMNS:
        raise ValueError(
            f"de_train.parquet のメタ列が想定と一致しません: {cols[: len(META_COLUMNS)]}"
        )
    gene_names = cols[len(META_COLUMNS) :]

    sub_genes, sub_ids = _parse_sample_submission_header_and_ids(raw_bytes["sample_submission.csv"])
    if sub_genes != gene_names:
        raise ValueError("de_train.parquet と sample_submission.csv の遺伝子列順が一致しません")

    test_id, test_ct, test_sm = _parse_id_map(raw_bytes["id_map.csv"])
    if not np.array_equal(test_id, sub_ids):
        raise ValueError("id_map.csv と sample_submission.csv の id 順が一致しません")

    cell_type = tuple(str(v) for v in de["cell_type"].to_list())
    sm_name = tuple(str(v) for v in de["sm_name"].to_list())
    smiles = tuple(str(v) for v in de["SMILES"].to_list())
    if any(not s for s in smiles):
        raise ValueError("de_train.parquet に空の SMILES があります")
    control = de["control"].to_numpy().astype(bool, copy=True)

    train_pairs = list(zip(cell_type, sm_name, strict=True))
    if len(set(train_pairs)) != len(train_pairs):
        raise ValueError("de_train.parquet に重複した (cell_type, sm_name) ペアがあります")

    sm_to_smiles: dict[str, str] = {}
    for sm, smi in zip(sm_name, smiles, strict=True):
        prev = sm_to_smiles.get(sm)
        if prev is not None and prev != smi:
            raise ValueError(f"化合物 {sm!r} に複数の SMILES が紐付いています")
        sm_to_smiles[sm] = smi

    missing_test_sm = sorted(set(test_sm) - set(sm_to_smiles))
    if missing_test_sm:
        raise ValueError(f"学習データに存在しないテスト化合物があります: {missing_test_sm[:5]}")
    test_smiles = tuple(sm_to_smiles[sm] for sm in test_sm)

    test_pairs = list(zip(test_ct, test_sm, strict=True))
    if len(set(test_pairs)) != len(test_pairs):
        raise ValueError("id_map.csv に重複した (cell_type, sm_name) ペアがあります")
    overlap = set(train_pairs) & set(test_pairs)
    if overlap:
        raise ValueError(f"学習とテストで (cell_type, sm_name) が重複しています: {len(overlap)} 件")

    y = de.select(list(gene_names)).to_numpy().astype(np.float64, copy=True)
    if y.shape != (len(cell_type), len(gene_names)):
        raise ValueError(f"目的変数行列の形状が不正です: {y.shape}")
    if not bool(np.isfinite(y).all()):
        raise ValueError("de_train.parquet の目的変数に NaN または Inf が含まれています")

    return Dataset(
        cell_type=cell_type,
        sm_name=sm_name,
        smiles=smiles,
        control=control,
        y=y,
        gene_names=gene_names,
        test_id=test_id,
        test_cell_type=test_ct,
        test_sm_name=test_sm,
        test_smiles=test_smiles,
        data_hash=_manifest_hash(file_hashes),
        file_hashes=file_hashes,
    )


def write_submission(
    path: Path,
    test_id: np.ndarray,
    gene_names: Sequence[str],
    preds: np.ndarray,
) -> None:
    """予測行列を公式提出形式の CSV として書き出す。"""
    arr = np.asarray(preds, dtype=np.float64)
    if arr.shape != (len(test_id), len(gene_names)):
        raise ValueError(
            f"提出予測の形状が不正です: {arr.shape} != {(len(test_id), len(gene_names))}"
        )
    if not bool(np.isfinite(arr).all()):
        raise ValueError("提出予測に NaN または Inf が含まれています")

    data: dict[str, np.ndarray] = {"id": np.asarray(test_id, dtype=np.int64)}
    for j, gene in enumerate(gene_names):
        data[gene] = arr[:, j]
    pl.DataFrame(data).write_csv(path)


def read_submission_matrix(
    path: Path,
    expected_ids: np.ndarray,
    expected_genes: Sequence[str],
) -> np.ndarray:
    """保存済み提出 CSV を読み込み、列順・ID・形状・有限性を厳密検証して予測行列を返す。"""
    if not path.is_file():
        raise FileNotFoundError(f"提出ファイルがありません: {path}")
    df = pl.read_csv(path)
    expected_cols = ("id", *expected_genes)
    if tuple(df.columns) != expected_cols:
        raise ValueError("提出 CSV の列名または列順が公式仕様と一致しません")
    if df.height != len(expected_ids):
        raise ValueError(f"提出 CSV の行数が一致しません: {df.height} != {len(expected_ids)}")
    id_series = df["id"]
    if id_series.null_count() > 0:
        raise ValueError("提出 CSV の id 列に欠損があります")
    if not id_series.dtype.is_integer():
        raise ValueError(
            f"提出 CSV の id 列は整数型が必要です（非整数または小数・文字列を検出: {id_series.dtype}）"
        )
    actual_ids = id_series.to_numpy().astype(np.int64, copy=False)
    if not np.array_equal(actual_ids, expected_ids):
        raise ValueError("提出 CSV の id 列が公式順序と一致しません")
    matrix = df.select(list(expected_genes)).to_numpy().astype(np.float64, copy=True)
    if matrix.shape != (len(expected_ids), len(expected_genes)):
        raise ValueError(f"提出予測の形状が不正です: {matrix.shape}")
    if not bool(np.isfinite(matrix).all()):
        raise ValueError("提出 CSV に NaN または Inf が含まれています")
    return matrix
