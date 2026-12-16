"""#095 の特徴量変換（SVD / TF-IDF / 直接対応遺伝子）と外側学習行限定のターゲット変換。"""

from __future__ import annotations

import hashlib
import json
import platform
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import scipy
import sklearn
from inputs import ROOT, sparse_shape
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer

from kumite.contracts import (
    ArraySchema,
    ArtifactContract,
    CheckRecorder,
    DerivedAssetContract,
    DerivedAssetStore,
    JsonSchema,
    NpzSchema,
)
from kumite.provenance import array_sha256
from kumite.quality_gates import SourceSpec

if TYPE_CHECKING:
    from pathlib import Path

REPO = ROOT.parents[1]

SVD_N_ITER = 7
SVD_CACHE_SCHEMA_VERSION = 2


def _csr_content_sha256(mat: sparse.csr_matrix) -> str:
    """CSR 行列の実際の値・構造（shape, data, indices, indptr）の SHA-256 を返す。"""
    csr = mat.tocsr()
    h = hashlib.sha256()
    r, c = sparse_shape(csr)
    h.update(f"{r}x{c}:".encode())
    h.update(np.ascontiguousarray(csr.data).tobytes())
    h.update(np.ascontiguousarray(csr.indices).tobytes())
    h.update(np.ascontiguousarray(csr.indptr).tobytes())
    return h.hexdigest()


def _svd_generator_spec(settings: dict[str, object]) -> SourceSpec:
    """SVD 派生キャッシュの生成コード・共通基盤・実効設定を束ねる SourceSpec を返す。"""
    rel_prefix = ROOT.relative_to(REPO).as_posix()
    files = [
        f"{rel_prefix}/src/features.py",
        f"{rel_prefix}/src/inputs.py",
        *(p.relative_to(REPO).as_posix() for p in (REPO / "src/kumite").glob("*.py")),
    ]
    return SourceSpec(
        root=REPO,
        files=tuple(sorted(files)),
        settings=settings,
        import_roots=("src", f"{rel_prefix}/src"),
    )


def _svd_runtime_info() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
    }


@dataclass(frozen=True)
class InputTransform:
    """fold の学習行のみで fit された入力前処理器。"""

    tfidf: TfidfTransformer | None
    svd: TruncatedSVD
    direct_cols: np.ndarray | None
    add_cell_stats: bool
    mean_: np.ndarray
    std_: np.ndarray
    cache_receipt: Mapping[str, object] | None = None

    def transform(self, x: sparse.csr_matrix) -> np.ndarray:
        work = self.tfidf.transform(x) if self.tfidf is not None else x
        emb = np.asarray(self.svd.transform(work), dtype=np.float32)
        parts: list[np.ndarray] = [emb]
        if self.direct_cols is not None and len(self.direct_cols) > 0:
            parts.append(np.asarray(x[:, self.direct_cols].toarray(), dtype=np.float32))
        if self.add_cell_stats:
            parts.append(compute_cell_stats(x))
        out = np.hstack(parts) if len(parts) > 1 else emb
        return ((out - self.mean_) / self.std_).astype(np.float32, copy=False)


def compute_cell_stats(x: sparse.csr_matrix) -> np.ndarray:
    """細胞（行）ごとの発現統計量 5 特徴（非ゼロ率・総和・平均・標準偏差・最大値）を返す。"""
    csr = x.tocsr()
    _, n_cols = sparse_shape(csr)
    nnz_per_row = np.diff(csr.indptr).astype(np.float32)
    nnz_rate = nnz_per_row / float(max(1, n_cols))
    row_sum = np.asarray(csr.sum(axis=1)).ravel().astype(np.float32)
    row_mean = row_sum / float(max(1, n_cols))
    row_sq_mean = np.asarray(csr.power(2).sum(axis=1)).ravel().astype(np.float32) / float(
        max(1, n_cols)
    )
    row_std = np.sqrt(np.maximum(row_sq_mean - row_mean * row_mean, 0.0)).astype(np.float32)
    row_max = np.asarray(csr.max(axis=1).toarray()).ravel().astype(np.float32)
    return np.column_stack(
        [nnz_rate, np.log1p(np.maximum(row_sum, 0.0)), row_mean, row_std, row_max]
    ).astype(np.float32, copy=False)


def select_cite_direct_columns(
    x_train: sparse.csr_matrix,
    feature_names: tuple[str, ...],
    target_names: tuple[str, ...],
    *,
    top_var_k: int = 128,
) -> np.ndarray:
    """ターゲットタンパク質と遺伝子シンボル一致する列 + 学習行の高分散遺伝子列を返す。"""
    target_set = set(target_names)
    matched: list[int] = []
    for idx, col in enumerate(feature_names):
        symbol = col.split("_", 1)[1] if "_" in col else col
        if symbol in target_set:
            matched.append(idx)

    # 外側学習行のみで列分散を計算する
    mean = np.asarray(x_train.mean(axis=0)).ravel()
    sq_mean = np.asarray(x_train.power(2).mean(axis=0)).ravel()
    var = np.maximum(sq_mean - mean * mean, 0.0)
    k = min(top_var_k, len(feature_names))
    top_var = np.argsort(var)[::-1][:k].tolist()

    selected = sorted(set(matched) | set(top_var))
    return np.asarray(selected, dtype=np.int32)


def fit_input_transform(
    x_train: sparse.csr_matrix,
    *,
    n_components: int,
    use_tfidf: bool,
    seed: int,
    n_iter: int = SVD_N_ITER,
    direct_cols: np.ndarray | None = None,
    add_cell_stats: bool = False,
    cache_dir: Path | None = None,
    recorder: CheckRecorder | None = None,
) -> InputTransform:
    """外側学習行のみで入力前処理（TF-IDF + TruncatedSVD + 列標準化）を fit する。

    P2-2 追加 EDA で Multiome 非ゼロ値の 0.12% が < e^-1、10.32% が < 1.0 と確認したため、
    負値を生む sublinear_tf=True は使わず sublinear_tf=False を採用する。
    cache_dir 指定時は DerivedAssetStore を通じて入力ハッシュ・設定・コード・成果物ハッシュ・
    生成証跡を fail-closed 照合する。
    """
    tfidf: TfidfTransformer | None = None
    if use_tfidf:
        tfidf = TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True, sublinear_tf=False)
        work = tfidf.fit_transform(x_train)
    else:
        work = x_train

    work_csr = sparse.csr_matrix(work)
    w_rows, w_cols = sparse_shape(work_csr)
    k = min(n_components, max(1, min(w_rows, w_cols) - 1))

    svd = TruncatedSVD(n_components=k, random_state=seed, n_iter=n_iter)
    cache_receipt: Mapping[str, object] | None = None
    if cache_dir is not None:
        x_sha = _csr_content_sha256(x_train)
        settings: dict[str, object] = {
            "kind": "input_svd",
            "n_components": k,
            "n_iter": n_iter,
            "seed": seed,
            "use_tfidf": use_tfidf,
            "tfidf_norm": "l2" if use_tfidf else None,
            "tfidf_use_idf": use_tfidf,
            "tfidf_smooth_idf": use_tfidf,
            "tfidf_sublinear_tf": False,
        }
        contract = DerivedAssetContract(
            name="input_svd_fold",
            schema_version=SVD_CACHE_SCHEMA_VERSION,
            input_hashes={"x_train_csr": x_sha},
            upstream_assets=(),
            generator=_svd_generator_spec(settings),
            runtime=_svd_runtime_info(),
            output_contract=ArtifactContract(
                rules={
                    "svd.npz": NpzSchema(
                        members={
                            "components": ArraySchema(
                                shape=(k, w_cols), dtype="float32", finite="all"
                            ),
                            "emb": ArraySchema(shape=(w_rows, k), dtype="float32", finite="all"),
                        }
                    ),
                    "provenance.json": JsonSchema(
                        required_keys=(
                            "kind",
                            "x_train_csr_sha256",
                            "components_sha256",
                            "emb_sha256",
                            "n_components",
                            "n_iter",
                            "seed",
                            "use_tfidf",
                        )
                    ),
                },
                allow_extra=False,
            ),
        )
        _, contract_sha = contract.snapshot()
        entry_dir = cache_dir / f"in_{contract_sha[:24]}"

        def _compute(out_dir: Path) -> None:
            computed_emb = np.asarray(svd.fit_transform(work_csr), dtype=np.float32)
            computed_comp = np.asarray(svd.components_, dtype=np.float32)
            np.savez(out_dir / "svd.npz", components=computed_comp, emb=computed_emb)
            prov = {
                "kind": "input_svd",
                "x_train_csr_sha256": x_sha,
                "components_sha256": array_sha256(computed_comp),
                "emb_sha256": array_sha256(computed_emb),
                "n_components": k,
                "n_iter": n_iter,
                "seed": seed,
                "use_tfidf": use_tfidf,
            }
            (out_dir / "provenance.json").write_text(
                json.dumps(prov, sort_keys=True, indent=2) + "\n", encoding="utf-8"
            )

        files_dir, cache_receipt = DerivedAssetStore().get_or_compute(
            entry_dir, contract, compute=_compute, upstream_roots={}, recorder=recorder
        )
        prov_doc = json.loads((files_dir / "provenance.json").read_text(encoding="utf-8"))
        with np.load(files_dir / "svd.npz") as z:
            comp = np.asarray(z["components"], dtype=np.float32)
            emb = np.asarray(z["emb"], dtype=np.float32)
        if prov_doc.get("x_train_csr_sha256") != x_sha:
            raise ValueError("入力 SVD キャッシュの x_train_csr_sha256 が一致しません")
        if prov_doc.get("components_sha256") != array_sha256(comp):
            raise ValueError("入力 SVD キャッシュの components ハッシュが生成証跡と一致しません")
        if prov_doc.get("emb_sha256") != array_sha256(emb):
            raise ValueError("入力 SVD キャッシュの emb ハッシュが生成証跡と一致しません")
        svd.components_ = comp
    else:
        emb = np.asarray(svd.fit_transform(work_csr), dtype=np.float32)

    parts: list[np.ndarray] = [emb]
    if direct_cols is not None and len(direct_cols) > 0:
        parts.append(np.asarray(x_train[:, direct_cols].toarray(), dtype=np.float32))
    if add_cell_stats:
        parts.append(compute_cell_stats(x_train))
    feat = np.hstack(parts) if len(parts) > 1 else emb

    mean_ = feat.mean(axis=0, keepdims=True).astype(np.float32)
    std_ = feat.std(axis=0, keepdims=True).astype(np.float32)
    std_ = np.where(std_ < 1e-6, 1.0, std_).astype(np.float32)
    return InputTransform(
        tfidf=tfidf,
        svd=svd,
        direct_cols=direct_cols,
        add_cell_stats=add_cell_stats,
        mean_=mean_,
        std_=std_,
        cache_receipt=cache_receipt,
    )


def compute_basis_hash(components: np.ndarray, mean_vec: np.ndarray) -> str:
    """ターゲット低ランク基底 (components, mean_vec) の決定的な SHA-256 を返す。"""
    payload = (
        f"{array_sha256(np.ascontiguousarray(components, dtype=np.float32))}:"
        f"{array_sha256(np.ascontiguousarray(mean_vec, dtype=np.float32))}"
    ).encode()
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class TargetBasis:
    """外側学習行のみで fit された Multiome ターゲット低ランク基底。

    Y ≈ Z @ components + mean_vec
    """

    mean_vec: np.ndarray  # (n_targets,) float32
    components: np.ndarray  # (n_components, n_targets) float32
    train_indices_hash: str
    basis_hash: str
    cache_receipt: Mapping[str, object] | None = None

    def project(self, y: sparse.csr_matrix) -> np.ndarray:
        """スパースターゲット行列 Y を低ランク座標 Z = (Y - mu) @ V^T へ射影する。"""
        v_t = self.components.T.astype(np.float32, copy=False)
        centered_proj = np.asarray(y @ v_t, dtype=np.float32)
        mu_proj = (self.mean_vec @ v_t).astype(np.float32, copy=False)
        return (centered_proj - mu_proj[None, :]).astype(np.float32, copy=False)

    def reconstruct(self, z: np.ndarray) -> np.ndarray:
        """低ランク座標 Z から原次元ターゲット Y_hat = Z @ V + mu を復元する。"""
        return (z @ self.components + self.mean_vec[None, :]).astype(np.float32, copy=False)


def fit_target_svd(
    y_all: sparse.csr_matrix,
    train_indices: np.ndarray,
    *,
    n_components: int,
    seed: int,
    n_iter: int = SVD_N_ITER,
    cache_dir: Path | None = None,
    recorder: CheckRecorder | None = None,
) -> TargetBasis:
    """全ターゲット行列 y_all から関数内部で train_indices のみを抽出して低ランク基底を fit する。

    fit 対象とインデックス配列を一体化することで、誤った部分集合の引き渡しを防ぐ（P2-5）。
    cache_dir 指定時は DerivedAssetStore を通じて入力・インデックス・設定・コード・成果物ハッシュ・
    生成時の fit 証跡を fail-closed 照合する（P1-1）。
    """
    if not sparse.isspmatrix_csr(y_all):
        y_all = y_all.tocsr()
    idx = np.asarray(train_indices, dtype=np.int64)
    n_all, y_cols = sparse_shape(y_all)
    if idx.ndim != 1 or len(idx) == 0:
        raise ValueError("train_indices は空でない 1 次元配列である必要があります")
    if int(idx.min()) < 0 or int(idx.max()) >= n_all:
        raise ValueError(f"train_indices が範囲外です: [0, {n_all})")
    if len(np.unique(idx)) != len(idx):
        raise ValueError("train_indices に重複があります")

    y_train = y_all[idx]
    idx_hash = array_sha256(idx)
    k = min(n_components, max(1, min(len(idx), y_cols) - 1))

    if cache_dir is not None:
        y_sha = _csr_content_sha256(y_train)
        settings: dict[str, object] = {
            "kind": "target_svd",
            "n_components": k,
            "n_iter": n_iter,
            "seed": seed,
        }
        contract = DerivedAssetContract(
            name="target_svd_fold",
            schema_version=SVD_CACHE_SCHEMA_VERSION,
            input_hashes={"y_train_csr": y_sha, "train_indices": idx_hash},
            upstream_assets=(),
            generator=_svd_generator_spec(settings),
            runtime=_svd_runtime_info(),
            output_contract=ArtifactContract(
                rules={
                    "basis.npz": NpzSchema(
                        members={
                            "components": ArraySchema(
                                shape=(k, y_cols), dtype="float32", finite="all"
                            ),
                            "mean_vec": ArraySchema(shape=(y_cols,), dtype="float32", finite="all"),
                        }
                    ),
                    "provenance.json": JsonSchema(
                        required_keys=(
                            "kind",
                            "y_train_csr_sha256",
                            "train_indices_hash",
                            "basis_hash",
                            "n_components",
                            "n_iter",
                            "seed",
                        )
                    ),
                },
                allow_extra=False,
            ),
        )
        _, contract_sha = contract.snapshot()
        entry_dir = cache_dir / f"tgt_{contract_sha[:24]}"

        def _compute(out_dir: Path) -> None:
            mean_v = np.asarray(y_train.mean(axis=0)).ravel().astype(np.float32)
            svd = TruncatedSVD(n_components=k, random_state=seed, n_iter=n_iter)
            svd.fit(y_train)
            comp = np.asarray(svd.components_, dtype=np.float32)
            b_hash = compute_basis_hash(comp, mean_v)
            np.savez(out_dir / "basis.npz", components=comp, mean_vec=mean_v)
            prov = {
                "kind": "target_svd",
                "y_train_csr_sha256": y_sha,
                "train_indices_hash": idx_hash,
                "basis_hash": b_hash,
                "n_components": k,
                "n_iter": n_iter,
                "seed": seed,
            }
            (out_dir / "provenance.json").write_text(
                json.dumps(prov, sort_keys=True, indent=2) + "\n", encoding="utf-8"
            )

        files_dir, cache_receipt = DerivedAssetStore().get_or_compute(
            entry_dir, contract, compute=_compute, upstream_roots={}, recorder=recorder
        )
        prov_doc = json.loads((files_dir / "provenance.json").read_text(encoding="utf-8"))
        with np.load(files_dir / "basis.npz") as z:
            components = np.asarray(z["components"], dtype=np.float32)
            mean_vec = np.asarray(z["mean_vec"], dtype=np.float32)
        if prov_doc.get("y_train_csr_sha256") != y_sha:
            raise ValueError("ターゲット SVD キャッシュの y_train_csr_sha256 が一致しません")
        if prov_doc.get("train_indices_hash") != idx_hash:
            raise ValueError("ターゲット SVD キャッシュの train_indices_hash が一致しません")
        actual_basis_hash = compute_basis_hash(components, mean_vec)
        if prov_doc.get("basis_hash") != actual_basis_hash:
            raise ValueError("ターゲット SVD キャッシュの basis_hash が生成証跡と一致しません")
        return TargetBasis(
            mean_vec=mean_vec,
            components=components,
            train_indices_hash=str(prov_doc["train_indices_hash"]),
            basis_hash=actual_basis_hash,
            cache_receipt=cache_receipt,
        )

    mean_vec = np.asarray(y_train.mean(axis=0)).ravel().astype(np.float32)
    svd = TruncatedSVD(n_components=k, random_state=seed, n_iter=n_iter)
    svd.fit(y_train)
    components = np.asarray(svd.components_, dtype=np.float32)
    return TargetBasis(
        mean_vec=mean_vec,
        components=components,
        train_indices_hash=idx_hash,
        basis_hash=compute_basis_hash(components, mean_vec),
    )
