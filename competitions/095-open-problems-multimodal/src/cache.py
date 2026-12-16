"""#095 の派生キャッシュ（HDF5 → 2 パス省メモリ CSR スパース行列 + evaluation_ids 全件照合索引）。

DerivedAssetStore を通じて上位原本ハッシュ・生成契約・出力スキーマ・元 CSV 全件照合証跡を照合する。
"""

from __future__ import annotations

import json
import platform
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import scipy
from inputs import (
    N_CITE_EVAL_ROWS,
    N_CITE_FEATURES,
    N_CITE_TARGETS,
    N_CITE_TEST,
    N_CITE_TRAIN,
    N_EVAL_ROWS,
    N_MULTI_EVAL_CELLS,
    N_MULTI_EVAL_ROWS,
    N_MULTI_FEATURES,
    N_MULTI_TARGETS,
    N_MULTI_TEST,
    N_MULTI_TRAIN,
    ROOT,
    DataManifest,
    donor_day_arrays,
    iter_h5_chunks,
    load_metadata,
    read_h5_axes,
)
from scipy import sparse

from kumite.contracts import (
    ArraySchema,
    ArtifactContract,
    CheckRecorder,
    DerivedAssetContract,
    DerivedAssetStore,
    JsonSchema,
    NpzSchema,
)
from kumite.provenance import file_sha256
from kumite.quality_gates import SourceSpec

if TYPE_CHECKING:
    from pathlib import Path

CACHE_DIR = ROOT / "outputs" / "derived_cache" / "sparse_v3"
CACHE_SCHEMA_VERSION = 3
CHUNK_ROWS = 4096
N_MULTI_GENES_PER_CELL = 3_512
EVAL_ALIGNMENT_EVIDENCE = "eval_alignment_evidence.json"


@dataclass(frozen=True)
class EvalIndexSpec:
    """evaluation_ids 整合検査の期待形状仕様（本番・合成データで同一検査関数を共有する）。"""

    n_eval_rows: int = N_EVAL_ROWS
    n_cite_eval_rows: int = N_CITE_EVAL_ROWS
    n_multi_eval_rows: int = N_MULTI_EVAL_ROWS
    n_cite_test: int = N_CITE_TEST
    n_cite_targets: int = N_CITE_TARGETS
    n_multi_test: int = N_MULTI_TEST
    n_multi_targets: int = N_MULTI_TARGETS
    n_multi_eval_cells: int = N_MULTI_EVAL_CELLS
    n_multi_genes_per_cell: int = N_MULTI_GENES_PER_CELL


def verify_eval_index_structure(
    eval_index: Mapping[str, np.ndarray],
    spec: EvalIndexSpec = EvalIndexSpec(),
) -> dict[str, int]:
    """整数評価インデックスの完全被覆・一意性・細胞別遺伝子数をオーバーフローなしで厳密検査する（P2-1, P2-2）。"""
    c_rids = np.asarray(eval_index["cite_row_ids"], dtype=np.int64)
    c_flat = np.asarray(eval_index["cite_flat_idx"], dtype=np.int32)
    m_rids = np.asarray(eval_index["multi_row_ids"], dtype=np.int64)
    m_cidx = np.asarray(eval_index["multi_cell_idx"], dtype=np.int32)
    m_gidx = np.asarray(eval_index["multi_gene_idx"], dtype=np.int32)

    if len(c_rids) != spec.n_cite_eval_rows or len(c_flat) != spec.n_cite_eval_rows:
        raise ValueError(
            f"CITE evaluation 行数不一致: {len(c_rids)} / {len(c_flat)} != {spec.n_cite_eval_rows}"
        )
    if (
        len(m_rids) != spec.n_multi_eval_rows
        or len(m_cidx) != spec.n_multi_eval_rows
        or len(m_gidx) != spec.n_multi_eval_rows
    ):
        raise ValueError(
            f"Multiome evaluation 行数不一致: {len(m_rids)} != {spec.n_multi_eval_rows}"
        )
    if len(c_rids) + len(m_rids) != spec.n_eval_rows:
        raise ValueError("evaluation_ids の総行数が期待と一致しません")

    # 1. ソートによる 0..n_eval_rows-1 完全連番検証（uint8 オーバーフローを完全に排除）
    all_rids = np.concatenate([c_rids, m_rids])
    all_rids.sort()
    if len(all_rids) > 0:
        if int(all_rids[0]) != 0 or int(all_rids[-1]) != spec.n_eval_rows - 1:
            raise ValueError("evaluation_ids の row_id が 0..N-1 の範囲と一致しません")
        if len(all_rids) > 1 and np.any(np.diff(all_rids) != 1):
            raise ValueError("evaluation_ids の row_id に重複または欠落があります")
    del all_rids

    # 2. CITE の全 (cell, protein) 座標をソートによる完全連番検証
    expected_cite_total = spec.n_cite_test * spec.n_cite_targets
    if expected_cite_total != spec.n_cite_eval_rows:
        raise ValueError("EvalIndexSpec の CITE 行数と細胞×ターゲット積が一致しません")
    sorted_c_flat = np.sort(c_flat)
    if len(sorted_c_flat) > 0:
        if int(sorted_c_flat[0]) != 0 or int(sorted_c_flat[-1]) != expected_cite_total - 1:
            raise ValueError("CITE-seq の (cell, protein) 座標が範囲外または欠落しています")
        if len(sorted_c_flat) > 1 and np.any(np.diff(sorted_c_flat) != 1):
            raise ValueError("CITE-seq の (cell, protein) 座標に重複または欠落があります")
    del sorted_c_flat

    # 3. Multiome の値域、評価細胞数、細胞別評価遺伝子数（3,512 固定）、ペア一意性
    if len(m_cidx) > 0 and (int(m_cidx.min()) < 0 or int(m_cidx.max()) >= spec.n_multi_test):
        raise ValueError("multi_cell_idx が範囲外です")
    if len(m_gidx) > 0 and (int(m_gidx.min()) < 0 or int(m_gidx.max()) >= spec.n_multi_targets):
        raise ValueError("multi_gene_idx が範囲外です")
    cell_counts = np.bincount(m_cidx, minlength=spec.n_multi_test)
    nonzero_counts = cell_counts[cell_counts > 0]
    if len(nonzero_counts) != spec.n_multi_eval_cells:
        raise ValueError(
            f"Multiome 評価細胞数不一致: got={len(nonzero_counts)}, expected={spec.n_multi_eval_cells}"
        )
    if not np.all(nonzero_counts == spec.n_multi_genes_per_cell):
        raise ValueError(
            f"Multiome の細胞別評価遺伝子数がすべて {spec.n_multi_genes_per_cell} ではありません"
            f"（min={int(nonzero_counts.min())}, max={int(nonzero_counts.max())}）"
        )
    pair_keys = m_cidx.astype(np.int64) * np.int64(spec.n_multi_targets) + m_gidx.astype(np.int64)
    pair_keys.sort()
    if len(pair_keys) > 1 and np.any(np.diff(pair_keys) == 0):
        raise ValueError("Multiome の (cell_idx, gene_idx) 評価座標に重複があります")
    del pair_keys

    return {
        "n_eval_rows": spec.n_eval_rows,
        "n_cite_eval_rows": spec.n_cite_eval_rows,
        "n_multi_eval_rows": spec.n_multi_eval_rows,
        "n_multi_eval_cells": spec.n_multi_eval_cells,
        "n_multi_genes_per_cell": spec.n_multi_genes_per_cell,
    }


def verify_eval_index_against_csv(
    *,
    eval_csv: Path,
    eval_index: Mapping[str, np.ndarray],
    cite_test_cells: list[str],
    cite_targets: list[str],
    multi_test_cells: list[str],
    multi_targets: list[str],
    spec: EvalIndexSpec = EvalIndexSpec(),
    chunk_rows: int = 5_000_000,
) -> dict[str, object]:
    """整数座標から (cell_id, gene_id) へ逆変換し、元 evaluation_ids.csv の全件と独立照合する（P1-1）。"""
    summary = verify_eval_index_structure(eval_index, spec)

    c_rids = np.asarray(eval_index["cite_row_ids"], dtype=np.int64)
    c_flat = np.asarray(eval_index["cite_flat_idx"], dtype=np.int32)
    m_rids = np.asarray(eval_index["multi_row_ids"], dtype=np.int64)
    m_cidx = np.asarray(eval_index["multi_cell_idx"], dtype=np.int32)
    m_gidx = np.asarray(eval_index["multi_gene_idx"], dtype=np.int32)

    # row_id -> (modality: 0=cite/1=multi, cell_idx, gene_idx) の逆引きテーブル（全件 O(1) 照合）
    row_mod = np.full(spec.n_eval_rows, -1, dtype=np.int8)
    row_cell = np.empty(spec.n_eval_rows, dtype=np.int32)
    row_gene = np.empty(spec.n_eval_rows, dtype=np.int32)

    row_mod[c_rids] = 0
    row_cell[c_rids] = (c_flat // np.int32(spec.n_cite_targets)).astype(np.int32, copy=False)
    row_gene[c_rids] = (c_flat % np.int32(spec.n_cite_targets)).astype(np.int32, copy=False)

    row_mod[m_rids] = 1
    row_cell[m_rids] = m_cidx
    row_gene[m_rids] = m_gidx

    cite_cell_arr = np.asarray(cite_test_cells, dtype=object)
    cite_gene_arr = np.asarray(cite_targets, dtype=object)
    multi_cell_arr = np.asarray(multi_test_cells, dtype=object)
    multi_gene_arr = np.asarray(multi_targets, dtype=object)

    verified = 0
    for chunk in pd.read_csv(eval_csv, chunksize=chunk_rows):
        rids = chunk["row_id"].to_numpy(dtype=np.int64)
        n = len(rids)
        if not np.array_equal(rids, np.arange(verified, verified + n, dtype=np.int64)):
            raise ValueError("元 evaluation_ids.csv の row_id が 0 始まりの連番ではありません")

        csv_cells = chunk["cell_id"].to_numpy(dtype=object)
        csv_genes = chunk["gene_id"].to_numpy(dtype=object)
        mod = row_mod[rids]
        ci = row_cell[rids]
        gi = row_gene[rids]

        is_c = mod == 0
        if np.any(is_c):
            if not np.array_equal(cite_cell_arr[ci[is_c]], csv_cells[is_c]):
                raise ValueError(f"元 CSV と CITE cell_id が不一致です（chunk offset={verified}）")
            if not np.array_equal(cite_gene_arr[gi[is_c]], csv_genes[is_c]):
                raise ValueError(f"元 CSV と CITE gene_id が不一致です（chunk offset={verified}）")

        is_m = mod == 1
        if np.any(is_m):
            if not np.array_equal(multi_cell_arr[ci[is_m]], csv_cells[is_m]):
                raise ValueError(
                    f"元 CSV と Multiome cell_id が不一致です（chunk offset={verified}）"
                )
            if not np.array_equal(multi_gene_arr[gi[is_m]], csv_genes[is_m]):
                raise ValueError(
                    f"元 CSV と Multiome gene_id が不一致です（chunk offset={verified}）"
                )

        if np.any((mod != 0) & (mod != 1)):
            raise ValueError("未割り当ての row_id が存在します")
        verified += n

    if verified != spec.n_eval_rows:
        raise ValueError(f"全件照合行数が期待と一致しません: {verified} != {spec.n_eval_rows}")

    return {
        **summary,
        "verified_csv_rows": verified,
        "status": "passed",
    }


def save_csr(path: Path, mat: sparse.csr_matrix) -> None:
    shape = mat.shape
    if shape is None or len(shape) != 2:
        raise ValueError(f"CSR 形状が不正です: {shape}")
    np.savez(
        path,
        data=np.asarray(mat.data, dtype=np.float32),
        indices=np.asarray(mat.indices, dtype=np.int32),
        indptr=np.asarray(mat.indptr, dtype=np.int32),
        shape=np.asarray([int(shape[0]), int(shape[1])], dtype=np.int64),
    )


def load_csr(path: Path) -> sparse.csr_matrix:
    with np.load(path) as z:
        shape = z["shape"]
        return sparse.csr_matrix(
            (z["data"], z["indices"], z["indptr"]),
            shape=(int(shape[0]), int(shape[1])),
            dtype=np.float32,
        )


@dataclass(frozen=True)
class CachedData:
    """検証済み派生キャッシュのルートパスとメタ情報（形状・照合証跡は再ロードせず保持）。"""

    files_dir: Path
    receipt: dict[str, object]
    cite_donors: np.ndarray
    cite_days: np.ndarray
    cite_cell_types: np.ndarray
    multi_donors: np.ndarray
    multi_days: np.ndarray
    multi_cell_types: np.ndarray
    cite_feature_names: tuple[str, ...]
    cite_target_names: tuple[str, ...]
    multi_feature_names: tuple[str, ...]
    multi_target_names: tuple[str, ...]
    n_cite_test: int
    n_multi_test: int
    eval_index_sha256: str
    eval_alignment_evidence: dict[str, object]

    def load_cite_train_x(self) -> sparse.csr_matrix:
        return load_csr(self.files_dir / "cite_train_x.npz")

    def load_cite_test_x(self) -> sparse.csr_matrix:
        return load_csr(self.files_dir / "cite_test_x.npz")

    def load_cite_train_y(self) -> np.ndarray:
        return np.load(self.files_dir / "cite_train_y.npy")

    def load_multi_train_x(self) -> sparse.csr_matrix:
        return load_csr(self.files_dir / "multi_train_x.npz")

    def load_multi_test_x(self) -> sparse.csr_matrix:
        return load_csr(self.files_dir / "multi_test_x.npz")

    def load_multi_train_y(self) -> sparse.csr_matrix:
        return load_csr(self.files_dir / "multi_train_y.npz")

    def load_eval_index(self) -> dict[str, np.ndarray]:
        with np.load(self.files_dir / "eval_index.npz") as z:
            return {k: z[k] for k in z.files}


def _csr_schema() -> NpzSchema:
    return NpzSchema(
        members={
            "data": ArraySchema(shape=(None,), dtype="float32", finite="all"),
            "indices": ArraySchema(shape=(None,), dtype="int32", finite="all"),
            "indptr": ArraySchema(shape=(None,), dtype="int32", finite="all"),
            "shape": ArraySchema(shape=(2,), dtype="int64", finite="all"),
        }
    )


def _h5_to_csr(
    path: Path, n_rows: int, n_cols: int, *, chunk_rows: int = CHUNK_ROWS
) -> sparse.csr_matrix:
    """2 パス（nnz 計数→事前確保配列へ直接書込）でピークメモリを抑えつつ CSR へ変換する。"""
    indptr = np.zeros(n_rows + 1, dtype=np.int64)
    for start, end, chunk in iter_h5_chunks(path, chunk_rows=chunk_rows):
        if not np.all(np.isfinite(chunk)):
            raise ValueError(f"{path.name} に NaN/Inf が含まれています")
        indptr[start + 1 : end + 1] = np.count_nonzero(chunk, axis=1)
    np.cumsum(indptr, out=indptr)
    total_nnz = int(indptr[-1])
    if total_nnz > np.iinfo(np.int32).max:
        raise ValueError(f"{path.name} の非ゼロ要素数が int32 上限を超えています: {total_nnz}")

    data = np.empty(total_nnz, dtype=np.float32)
    indices = np.empty(total_nnz, dtype=np.int32)
    for start, end, chunk in iter_h5_chunks(path, chunk_rows=chunk_rows):
        nz_r, nz_c = np.nonzero(chunk)
        pos0 = int(indptr[start])
        pos1 = int(indptr[end])
        if pos1 - pos0 != len(nz_r):
            raise ValueError(f"{path.name} の 2 パス非ゼロ数が一致しません")
        data[pos0:pos1] = chunk[nz_r, nz_c]
        indices[pos0:pos1] = nz_c.astype(np.int32, copy=False)

    return sparse.csr_matrix(
        (data, indices, indptr.astype(np.int32, copy=False)),
        shape=(n_rows, n_cols),
        dtype=np.float32,
    )


def _build_eval_index(
    eval_csv: Path,
    cite_test_cells: list[str],
    cite_targets: list[str],
    multi_test_cells: list[str],
    multi_targets: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """evaluation_ids.csv を全件検証し、CITE/Multiome の整数座標配列を構築する。"""
    cite_cell_map = {c: i for i, c in enumerate(cite_test_cells)}
    cite_gene_map = {g: i for i, g in enumerate(cite_targets)}
    multi_cell_map = {c: i for i, c in enumerate(multi_test_cells)}
    multi_gene_map = {g: i for i, g in enumerate(multi_targets)}

    cite_row_ids = np.empty(N_CITE_EVAL_ROWS, dtype=np.int64)
    cite_flat_idx = np.empty(N_CITE_EVAL_ROWS, dtype=np.int32)
    multi_row_ids = np.empty(N_MULTI_EVAL_ROWS, dtype=np.int64)
    multi_cell_idx = np.empty(N_MULTI_EVAL_ROWS, dtype=np.int32)
    multi_gene_idx = np.empty(N_MULTI_EVAL_ROWS, dtype=np.int32)

    c_pos = 0
    m_pos = 0
    expected_row_id = 0
    for chunk in pd.read_csv(eval_csv, chunksize=5_000_000):
        rids = chunk["row_id"].to_numpy(dtype=np.int64)
        n = len(rids)
        if not np.array_equal(
            rids, np.arange(expected_row_id, expected_row_id + n, dtype=np.int64)
        ):
            raise ValueError("evaluation_ids.csv の row_id が 0 始まりの連番ではありません")
        expected_row_id += n

        c_c = chunk["cell_id"].map(cite_cell_map)
        is_cite = c_c.notna().to_numpy()
        if np.any(is_cite):
            c_g = chunk.loc[is_cite, "gene_id"].map(cite_gene_map)
            if c_g.isna().any():
                raise ValueError("evaluation_ids.csv の CITE-seq 行に未知の gene_id があります")
            k = int(is_cite.sum())
            cite_row_ids[c_pos : c_pos + k] = rids[is_cite]
            c_ci = c_c.loc[is_cite].to_numpy(dtype=np.int32)
            c_gi = c_g.to_numpy(dtype=np.int32)
            cite_flat_idx[c_pos : c_pos + k] = c_ci * np.int32(len(cite_targets)) + c_gi
            c_pos += k

        is_multi = ~is_cite
        if np.any(is_multi):
            m_c = chunk.loc[is_multi, "cell_id"].map(multi_cell_map)
            m_g = chunk.loc[is_multi, "gene_id"].map(multi_gene_map)
            if m_c.isna().any() or m_g.isna().any():
                raise ValueError(
                    "evaluation_ids.csv の Multiome 行に未知の cell_id/gene_id があります"
                )
            k = int(is_multi.sum())
            multi_row_ids[m_pos : m_pos + k] = rids[is_multi]
            multi_cell_idx[m_pos : m_pos + k] = m_c.to_numpy(dtype=np.int32)
            multi_gene_idx[m_pos : m_pos + k] = m_g.to_numpy(dtype=np.int32)
            m_pos += k

    if expected_row_id != N_EVAL_ROWS or c_pos != N_CITE_EVAL_ROWS or m_pos != N_MULTI_EVAL_ROWS:
        raise ValueError(
            f"evaluation_ids.csv 行数不一致: total={expected_row_id}, cite={c_pos}, multi={m_pos}"
        )
    if len(np.unique(multi_cell_idx)) != N_MULTI_EVAL_CELLS:
        raise ValueError("evaluation_ids.csv の Multiome 評価細胞数が期待と異なります")
    return cite_row_ids, cite_flat_idx, multi_row_ids, multi_cell_idx, multi_gene_idx


def contract(manifest: DataManifest) -> DerivedAssetContract:
    """派生キャッシュの生成契約と出力スキーマを定義する。"""
    rules = {
        "cite_train_x.npz": _csr_schema(),
        "cite_test_x.npz": _csr_schema(),
        "cite_train_y.npy": ArraySchema(
            shape=(N_CITE_TRAIN, N_CITE_TARGETS), dtype="float32", finite="all"
        ),
        "multi_train_x.npz": _csr_schema(),
        "multi_test_x.npz": _csr_schema(),
        "multi_train_y.npz": _csr_schema(),
        "meta_arrays.npz": NpzSchema(
            members={
                "cite_donors": ArraySchema(shape=(N_CITE_TRAIN,), dtype="int64", finite="all"),
                "cite_days": ArraySchema(shape=(N_CITE_TRAIN,), dtype="int64", finite="all"),
                "multi_donors": ArraySchema(shape=(N_MULTI_TRAIN,), dtype="int64", finite="all"),
                "multi_days": ArraySchema(shape=(N_MULTI_TRAIN,), dtype="int64", finite="all"),
            }
        ),
        "eval_index.npz": NpzSchema(
            members={
                "cite_row_ids": ArraySchema(shape=(N_CITE_EVAL_ROWS,), dtype="int64", finite="all"),
                "cite_flat_idx": ArraySchema(
                    shape=(N_CITE_EVAL_ROWS,), dtype="int32", finite="all"
                ),
                "multi_row_ids": ArraySchema(
                    shape=(N_MULTI_EVAL_ROWS,), dtype="int64", finite="all"
                ),
                "multi_cell_idx": ArraySchema(
                    shape=(N_MULTI_EVAL_ROWS,), dtype="int32", finite="all"
                ),
                "multi_gene_idx": ArraySchema(
                    shape=(N_MULTI_EVAL_ROWS,), dtype="int32", finite="all"
                ),
            }
        ),
        EVAL_ALIGNMENT_EVIDENCE: JsonSchema(
            required_keys=(
                "eval_csv_sha256",
                "eval_index_sha256",
                "verified_csv_rows",
                "n_eval_rows",
                "n_cite_eval_rows",
                "n_multi_eval_rows",
                "n_multi_eval_cells",
                "n_multi_genes_per_cell",
                "status",
            ),
            root_type="object",
        ),
        "names.json": JsonSchema(
            required_keys=(
                "cite_feature_names",
                "cite_target_names",
                "cite_cell_types",
                "multi_feature_names",
                "multi_target_names",
                "multi_cell_types",
                "n_cite_test",
                "n_multi_test",
            ),
            root_type="object",
        ),
    }
    generator = SourceSpec(
        ROOT,
        ("src/cache.py", "src/inputs.py"),
        {"schema_version": CACHE_SCHEMA_VERSION, "chunk_rows": CHUNK_ROWS},
        import_roots=("src",),
    )
    return DerivedAssetContract(
        name="sparse_v3",
        schema_version=CACHE_SCHEMA_VERSION,
        input_hashes=manifest.file_hashes,
        upstream_assets=(),
        generator=generator,
        runtime={
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        output_contract=ArtifactContract(rules=rules, allow_extra=False),
    )


def build_cache(manifest: DataManifest, stage: Path) -> None:
    """生データから CSR スパースキャッシュと全件照合済み評価インデックスを生成する。"""
    d = manifest.data_dir
    meta = load_metadata(d)

    c_tr_rows, c_tr_cols, c_tr_shape = read_h5_axes(d / "train_cite_inputs.h5")
    c_ty_rows, c_ty_cols, c_ty_shape = read_h5_axes(d / "train_cite_targets.h5")
    c_te_rows, c_te_cols, c_te_shape = read_h5_axes(d / "test_cite_inputs.h5")
    if c_tr_rows != c_ty_rows or c_tr_cols != c_te_cols:
        raise ValueError("CITE-seq の行・列アラインメントが一致しません")
    if c_tr_shape != (N_CITE_TRAIN, N_CITE_FEATURES) or c_ty_shape != (
        N_CITE_TRAIN,
        N_CITE_TARGETS,
    ):
        raise ValueError(f"CITE-seq train 形状異常: x={c_tr_shape}, y={c_ty_shape}")
    if c_te_shape != (N_CITE_TEST, N_CITE_FEATURES):
        raise ValueError(f"CITE-seq test 形状異常: {c_te_shape}")

    m_tr_rows, m_tr_cols, m_tr_shape = read_h5_axes(d / "train_multi_inputs.h5")
    m_ty_rows, m_ty_cols, m_ty_shape = read_h5_axes(d / "train_multi_targets.h5")
    m_te_rows, m_te_cols, m_te_shape = read_h5_axes(d / "test_multi_inputs.h5")
    if m_tr_rows != m_ty_rows or m_tr_cols != m_te_cols:
        raise ValueError("Multiome の行・列アラインメントが一致しません")
    if m_tr_shape != (N_MULTI_TRAIN, N_MULTI_FEATURES) or m_ty_shape != (
        N_MULTI_TRAIN,
        N_MULTI_TARGETS,
    ):
        raise ValueError(f"Multiome train 形状異常: x={m_tr_shape}, y={m_ty_shape}")
    if m_te_shape != (N_MULTI_TEST, N_MULTI_FEATURES):
        raise ValueError(f"Multiome test 形状異常: {m_te_shape}")

    cite_donors, cite_days, cite_cell_types = donor_day_arrays(meta, c_tr_rows, "citeseq")
    multi_donors, multi_days, multi_cell_types = donor_day_arrays(meta, m_tr_rows, "multiome")

    save_csr(
        stage / "cite_train_x.npz",
        _h5_to_csr(d / "train_cite_inputs.h5", N_CITE_TRAIN, N_CITE_FEATURES),
    )
    save_csr(
        stage / "cite_test_x.npz",
        _h5_to_csr(d / "test_cite_inputs.h5", N_CITE_TEST, N_CITE_FEATURES),
    )

    y_cite = np.vstack([chunk for _, _, chunk in iter_h5_chunks(d / "train_cite_targets.h5")])
    if not np.all(np.isfinite(y_cite)):
        raise ValueError("train_cite_targets.h5 に NaN/Inf が含まれています")
    np.save(stage / "cite_train_y.npy", y_cite.astype(np.float32, copy=False))

    save_csr(
        stage / "multi_train_x.npz",
        _h5_to_csr(d / "train_multi_inputs.h5", N_MULTI_TRAIN, N_MULTI_FEATURES),
    )
    save_csr(
        stage / "multi_test_x.npz",
        _h5_to_csr(d / "test_multi_inputs.h5", N_MULTI_TEST, N_MULTI_FEATURES),
    )
    save_csr(
        stage / "multi_train_y.npz",
        _h5_to_csr(d / "train_multi_targets.h5", N_MULTI_TRAIN, N_MULTI_TARGETS),
    )

    np.savez(
        stage / "meta_arrays.npz",
        cite_donors=cite_donors,
        cite_days=cite_days,
        multi_donors=multi_donors,
        multi_days=multi_days,
    )

    eval_csv = d / "evaluation_ids.csv"
    c_rids, c_flat, m_rids, m_cidx, m_gidx = _build_eval_index(
        eval_csv, c_te_rows, c_ty_cols, m_te_rows, m_ty_cols
    )
    eval_npz = stage / "eval_index.npz"
    np.savez(
        eval_npz,
        cite_row_ids=c_rids,
        cite_flat_idx=c_flat,
        multi_row_ids=m_rids,
        multi_cell_idx=m_cidx,
        multi_gene_idx=m_gidx,
    )

    # P1-1: 書き出した eval_index.npz を読み直して元 CSV 全件と独立逆変換照合し、証跡を封印する
    with np.load(eval_npz) as loaded:
        reloaded_index = {k: loaded[k] for k in loaded.files}
    alignment_report = verify_eval_index_against_csv(
        eval_csv=eval_csv,
        eval_index=reloaded_index,
        cite_test_cells=c_te_rows,
        cite_targets=c_ty_cols,
        multi_test_cells=m_te_rows,
        multi_targets=m_ty_cols,
        spec=EvalIndexSpec(),
    )
    evidence_doc = {
        **alignment_report,
        "eval_csv_sha256": manifest.file_hashes["evaluation_ids.csv"],
        "eval_index_sha256": file_sha256(eval_npz),
    }
    (stage / EVAL_ALIGNMENT_EVIDENCE).write_text(
        json.dumps(evidence_doc, indent=2, sort_keys=True), encoding="utf-8"
    )

    names_payload = {
        "cite_feature_names": c_tr_cols,
        "cite_target_names": c_ty_cols,
        "cite_cell_types": cite_cell_types.tolist(),
        "multi_feature_names": m_tr_cols,
        "multi_target_names": m_ty_cols,
        "multi_cell_types": multi_cell_types.tolist(),
        "n_cite_test": N_CITE_TEST,
        "n_multi_test": N_MULTI_TEST,
    }
    (stage / "names.json").write_text(json.dumps(names_payload), encoding="utf-8")


def _wrap_cached(files_dir: Path, receipt: dict[str, object]) -> CachedData:
    with np.load(files_dir / "meta_arrays.npz") as z:
        cite_donors = z["cite_donors"]
        cite_days = z["cite_days"]
        multi_donors = z["multi_donors"]
        multi_days = z["multi_days"]
    names = json.loads((files_dir / "names.json").read_text(encoding="utf-8"))
    evidence = json.loads((files_dir / EVAL_ALIGNMENT_EVIDENCE).read_text(encoding="utf-8"))
    return CachedData(
        files_dir=files_dir,
        receipt=receipt,
        cite_donors=cite_donors,
        cite_days=cite_days,
        cite_cell_types=np.asarray(names["cite_cell_types"], dtype=str),
        multi_donors=multi_donors,
        multi_days=multi_days,
        multi_cell_types=np.asarray(names["multi_cell_types"], dtype=str),
        cite_feature_names=tuple(names["cite_feature_names"]),
        cite_target_names=tuple(names["cite_target_names"]),
        multi_feature_names=tuple(names["multi_feature_names"]),
        multi_target_names=tuple(names["multi_target_names"]),
        n_cite_test=int(names["n_cite_test"]),
        n_multi_test=int(names["n_multi_test"]),
        eval_index_sha256=file_sha256(files_dir / "eval_index.npz"),
        eval_alignment_evidence=evidence,
    )


def load_cache(
    manifest: DataManifest,
    *,
    cache_dir: Path = CACHE_DIR,
    recorder: CheckRecorder | None = None,
    read_only: bool = False,
) -> CachedData:
    """DerivedAssetStore からキャッシュを取得（read_only=True なら verify_cached のみ）。"""
    store = DerivedAssetStore(lock_timeout_sec=0.0)
    asset_contract = contract(manifest)
    if read_only:
        files_dir, receipt = store.verify_cached(
            cache_dir, asset_contract, upstream_roots={}, recorder=recorder
        )
    else:
        files_dir, receipt = store.get_or_compute(
            cache_dir,
            asset_contract,
            upstream_roots={},
            compute=lambda stage: build_cache(manifest, stage),
            recorder=recorder,
        )
    if recorder is not None:
        recorder.run(
            "derived_cache",
            kind="asset",
            boundary="prepare",
            subject_hashes={"cache_manifest_sha256": str(receipt["manifest_sha256"])},
            check=lambda: {"cache_hit": bool(receipt.get("cache_hit", False))},
        )
    return _wrap_cached(files_dir, receipt)
