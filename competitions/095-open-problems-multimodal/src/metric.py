"""#095 の公式評価指標（行単位 Pearson 相関・マスク付き Multiome 評価）と後処理・不確実性評価。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from inputs import W_CITE, W_MULTI, sparse_shape
from scipy import sparse

METRIC_NAME = "Row-wise Pearson correlation (test-ratio weighted, multiome 3512-gene mask)"


def validate_finite_matrix(arr: np.ndarray, *, name: str) -> np.ndarray:
    """2 次元配列の有限性を生予測境界で検査する。"""
    arr = np.asarray(arr)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 2:
        raise ValueError(f"{name} の形状が不正です: {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} に NaN または Inf が含まれています")
    return arr


def row_zscore(arr: np.ndarray, *, eps: float = 1e-8) -> np.ndarray:
    """行ごとに平均 0・標準偏差 1 へ標準化する（Pearson 相関不変な後処理）。"""
    arr = validate_finite_matrix(arr, name="row_zscore_input").astype(np.float64, copy=False)
    mean = arr.mean(axis=1, keepdims=True)
    centered = arr - mean
    std = np.sqrt(np.mean(centered * centered, axis=1, keepdims=True))
    if np.any(std <= eps):
        raise ValueError("行標準偏差が 0 に近い予測行が含まれています（定数予測は -1.0 になる）")
    return (centered / std).astype(arr.dtype, copy=False)


def row_pearson_dense(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """密行列同士の行単位 Pearson 相関係数を返す。

    Kaggle 公式 P0 ダミー提出（全 0 予測 → Public/Private -1.000000）で確認した通り、
    予測行の分散が 0 の場合は -1.0 を返す。
    """
    yt = validate_finite_matrix(y_true, name="y_true").astype(np.float64, copy=False)
    yp = validate_finite_matrix(y_pred, name="y_pred").astype(np.float64, copy=False)
    if yt.shape != yp.shape:
        raise ValueError(f"形状不一致: y_true={yt.shape}, y_pred={yp.shape}")

    yt_c = yt - yt.mean(axis=1, keepdims=True)
    yp_c = yp - yp.mean(axis=1, keepdims=True)
    yt_norm = np.sqrt(np.sum(yt_c * yt_c, axis=1))
    yp_norm = np.sqrt(np.sum(yp_c * yp_c, axis=1))
    if np.any(yt_norm == 0.0):
        raise ValueError("正解行列に分散 0 の行が含まれています")

    denom = yt_norm * yp_norm
    corrs = np.full(yt.shape[0], -1.0, dtype=np.float64)
    valid = yp_norm > 0.0
    corrs[valid] = np.sum(yt_c[valid] * yp_c[valid], axis=1) / denom[valid]
    return np.clip(corrs, -1.0, 1.0)


def check_low_rank_pre_postprocess(
    z_pred: np.ndarray,
    components: np.ndarray,
    mean_vec: np.ndarray,
    *,
    chunk_rows: int = 2048,
    eps: float = 1e-8,
) -> dict[str, object]:
    """Multiome 低ランク予測を原空間へ復元した直後（行標準化前）の有限性・非定数性をチャンク検査する。"""
    z = validate_finite_matrix(z_pred, name="z_pred").astype(np.float64, copy=False)
    v = validate_finite_matrix(components, name="components").astype(np.float64, copy=False)
    mu = np.asarray(mean_vec, dtype=np.float64)
    if mu.ndim != 1 or not np.all(np.isfinite(mu)):
        raise ValueError(f"mean_vec が不正です: shape={mu.shape}")
    if z.shape[1] != v.shape[0] or v.shape[1] != mu.shape[0]:
        raise ValueError(f"低ランク形状不一致: Z={z.shape}, V={v.shape}, mu={mu.shape}")

    n_rows = z.shape[0]
    min_std = float("inf")
    for start in range(0, n_rows, chunk_rows):
        end = min(start + chunk_rows, n_rows)
        recon = z[start:end] @ v + mu[None, :]
        if not np.all(np.isfinite(recon)):
            raise ValueError("Multiome 原空間復元予測に NaN/Inf が含まれています")
        stds = np.std(recon, axis=1)
        cur_min = float(np.min(stds))
        if cur_min <= eps:
            raise ValueError("Multiome 原空間復元予測に分散 0 に近い行があります")
        if cur_min < min_std:
            min_std = cur_min
    return {"n_rows": n_rows, "min_row_std": min_std}


def row_pearson_low_rank(
    y_true: sparse.csr_matrix,
    z_pred: np.ndarray,
    components: np.ndarray,
    mean_vec: np.ndarray,
    *,
    chunk_rows: int = 2048,
) -> np.ndarray:
    """全遺伝子対象でのスパース正解 Y と低ランク予測 Y_hat = Z @ V + mu の行単位 Pearson 相関。"""
    if not sparse.isspmatrix_csr(y_true):
        y_true = y_true.tocsr()
    z = validate_finite_matrix(z_pred, name="z_pred").astype(np.float64, copy=False)
    v = validate_finite_matrix(components, name="components").astype(np.float64, copy=False)
    mu = np.asarray(mean_vec, dtype=np.float64)
    if mu.ndim != 1 or not np.all(np.isfinite(mu)):
        raise ValueError(f"mean_vec が不正です: shape={mu.shape}")
    y_rows, y_cols = sparse_shape(y_true)
    if y_rows != z.shape[0] or z.shape[1] != v.shape[0] or v.shape[1] != y_cols:
        raise ValueError(
            f"低ランク予測の形状不一致: Y={(y_rows, y_cols)}, Z={z.shape}, V={v.shape}"
        )
    if mu.shape[0] != y_cols:
        raise ValueError(f"mean_vec 長不一致: {mu.shape[0]} != {y_cols}")

    corrs = np.empty(y_rows, dtype=np.float64)
    for start in range(0, y_rows, chunk_rows):
        end = min(start + chunk_rows, y_rows)
        yt_chunk = y_true[start:end].toarray().astype(np.float64, copy=False)
        yp_chunk = z[start:end] @ v + mu[None, :]
        corrs[start:end] = row_pearson_dense(yt_chunk, yp_chunk)
    return corrs


def row_pearson_low_rank_masked(
    y_true: sparse.csr_matrix,
    z_pred: np.ndarray,
    components: np.ndarray,
    mean_vec: np.ndarray,
    eval_mask: np.ndarray,
    *,
    chunk_rows: int = 2048,
) -> np.ndarray:
    """各細胞の評価遺伝子インデックス eval_mask[i] のみで計算する厳密な行単位 Pearson 相関。"""
    if not sparse.isspmatrix_csr(y_true):
        y_true = y_true.tocsr()
    z = validate_finite_matrix(z_pred, name="z_pred").astype(np.float64, copy=False)
    v = validate_finite_matrix(components, name="components").astype(np.float64, copy=False)
    mu = np.asarray(mean_vec, dtype=np.float64)
    mask = np.asarray(eval_mask, dtype=np.int32)
    y_rows, y_cols = sparse_shape(y_true)
    if mask.ndim != 2 or mask.shape[0] != y_rows or mask.shape[1] < 2:
        raise ValueError(f"eval_mask 形状異常: {mask.shape} vs n_rows={y_rows}")
    if int(mask.min()) < 0 or int(mask.max()) >= y_cols:
        raise ValueError("eval_mask に範囲外の遺伝子インデックスがあります")
    if (
        y_rows != z.shape[0]
        or z.shape[1] != v.shape[0]
        or v.shape[1] != y_cols
        or mu.shape[0] != y_cols
    ):
        raise ValueError(
            f"低ランク予測の形状不一致: Y={(y_rows, y_cols)}, Z={z.shape}, V={v.shape}"
        )

    corrs = np.empty(y_rows, dtype=np.float64)
    for start in range(0, y_rows, chunk_rows):
        end = min(start + chunk_rows, y_rows)
        m_chunk = mask[start:end]
        row_idx = np.arange(end - start)[:, None]
        yt_full = y_true[start:end].toarray().astype(np.float64, copy=False)
        yp_full = z[start:end] @ v + mu[None, :]
        corrs[start:end] = row_pearson_dense(yt_full[row_idx, m_chunk], yp_full[row_idx, m_chunk])
    return corrs


@dataclass(frozen=True)
class ModalityScores:
    cite_folds: list[float]
    multi_folds: list[float]
    multi_full_folds: list[float]
    combined_folds: list[float]
    cite_oof: float
    multi_oof: float
    multi_full_oof: float
    combined_oof: float


def aggregate_modality_scores(
    cite_corrs: np.ndarray,
    cite_splits: list[tuple[np.ndarray, np.ndarray]],
    multi_corrs: np.ndarray,
    multi_splits: list[tuple[np.ndarray, np.ndarray]],
    *,
    multi_full_corrs: np.ndarray | None = None,
    w_cite: float = W_CITE,
    w_multi: float = W_MULTI,
) -> ModalityScores:
    """CITE-seq / Multiome の行相関ベクトルから fold 別・全体スコアを集計する。"""
    if len(cite_splits) != len(multi_splits):
        raise ValueError("CITE-seq と Multiome の fold 数が一致しません")
    full_c = multi_corrs if multi_full_corrs is None else multi_full_corrs
    cite_folds: list[float] = []
    multi_folds: list[float] = []
    multi_full_folds: list[float] = []
    combined_folds: list[float] = []
    for (_, c_val), (_, m_val) in zip(cite_splits, multi_splits, strict=True):
        c_score = float(np.mean(cite_corrs[c_val]))
        m_score = float(np.mean(multi_corrs[m_val]))
        mf_score = float(np.mean(full_c[m_val]))
        cite_folds.append(c_score)
        multi_folds.append(m_score)
        multi_full_folds.append(mf_score)
        combined_folds.append(float(w_cite * c_score + w_multi * m_score))

    cite_oof = float(np.mean(cite_corrs))
    multi_oof = float(np.mean(multi_corrs))
    multi_full_oof = float(np.mean(full_c))
    combined_oof = float(w_cite * cite_oof + w_multi * multi_oof)
    return ModalityScores(
        cite_folds=cite_folds,
        multi_folds=multi_folds,
        multi_full_folds=multi_full_folds,
        combined_folds=combined_folds,
        cite_oof=cite_oof,
        multi_oof=multi_oof,
        multi_full_oof=multi_full_oof,
        combined_oof=combined_oof,
    )


def paired_block_bootstrap(
    base_corrs: np.ndarray,
    cand_corrs: np.ndarray,
    blocks: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """ブロック（例: donor×day×cell_type）単位でペア再標本化し、差分平均の 95% CI を返す。"""
    base = np.asarray(base_corrs, dtype=np.float64)
    cand = np.asarray(cand_corrs, dtype=np.float64)
    blk = np.asarray(blocks)
    if base.shape != cand.shape or base.shape != blk.shape:
        raise ValueError("bootstrap 入力の形状が一致しません")

    diff = cand - base
    unique_blocks, inverse = np.unique(blk, return_inverse=True)
    block_sums = np.bincount(inverse, weights=diff)
    block_counts = np.bincount(inverse).astype(np.float64)

    rng = np.random.default_rng(seed)
    n_blk = len(unique_blocks)
    idx = rng.integers(0, n_blk, size=(n_boot, n_blk))
    boot_means = block_sums[idx].sum(axis=1) / block_counts[idx].sum(axis=1)
    return {
        "observed_diff": float(np.mean(diff)),
        "ci_low": float(np.quantile(boot_means, 0.025)),
        "ci_high": float(np.quantile(boot_means, 0.975)),
        "p_positive": float(np.mean(boot_means > 0.0)),
        "n_blocks": float(n_blk),
    }
